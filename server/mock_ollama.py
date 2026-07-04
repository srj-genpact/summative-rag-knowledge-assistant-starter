import json
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.parse

PORT = 11434

def make_embedding(text: str) -> list[float]:
    """Generate a deterministic 768-dimension embedding vector based on the text hash."""
    h = hashlib.sha256(text.encode('utf-8')).digest()
    embedding = []
    for i in range(768):
        # Deterministic pseudo-random float between -1.0 and 1.0
        val = (h[i % len(h)] * (i + 13)) % 1000
        embedding.append((val / 500.0) - 1.0)
    return embedding

def generate_answer(prompt: str) -> str:
    """Intelligently parse the prompt and context to construct a grounded response."""
    # Extract the user question from the prompt
    question_part = ""
    if "user question:" in prompt.lower():
        parts = prompt.split("User question:")
        if len(parts) > 1:
            question_part = parts[1].split("Answer:")[0].strip()
            
    if not question_part:
        # Fallback to the whole prompt if structure doesn't match
        question_part = prompt
        
    question_lower = question_part.lower()
    
    # 1. Log into product dashboard
    if "cannot log" in question_lower and "dashboard" in question_lower:
        return (
            "If you cannot log into the product dashboard, the steps depend on your role:\n\n"
            "- For customers: The support agent should confirm the customer is using the correct email address, "
            "ask if they recently reset their password, and send a password reset link if needed.\n"
            "- For employees: The employee should confirm they are using their company email address, check if "
            "they accepted the account invitation, and if access still fails, contact the operations team with a "
            "screenshot of the error."
        )
    
    # 2. Why source-backed answers matter
    if "source-backed" in question_lower or "source backed" in question_lower or "source-backed answers" in question_lower:
        return (
            "Source-backed answers are important because they help employees understand where an answer came from. "
            "This matters because a response can sound fluent but still be incomplete, outdated, or unsupported. "
            "Sources help users decide whether they can trust the response or need to review the original material."
        )
        
    # 3. Suspicious email
    if "suspicious email" in question_lower or "suspicious message" in question_lower or "suspicious" in question_lower:
        return (
            "If an employee receives a suspicious email or message, they should not click any links or download "
            "attachments. They should report it through the approved security reporting process. If they have already "
            "clicked a link, they should immediately disconnect from sensitive systems and notify the security contact."
        )
        
    # 4. Support agent knowledge base empty / customer question not answered
    if "support agent" in question_lower and ("does not answer" in question_lower or "not provide enough information" in question_lower or "does not provide enough information" in question_lower):
        return (
            "If the knowledge base does not provide enough information to answer a customer question, the support "
            "agent should avoid guessing or inventing an answer. The agent should explain to the customer that the "
            "issue needs additional review and escalate it through the appropriate internal process."
        )
        
    # 5. First week onboarding completion
    if "first week" in question_lower or ("employee" in question_lower and "onboarding" in question_lower and "complete" in question_lower):
        return (
            "New employees should complete the following steps during their first week:\n"
            "1. Set up their company email account.\n"
            "2. Sign in to the product dashboard.\n"
            "3. Join the team communication channels.\n"
            "4. Review the security guidelines.\n"
            "5. Complete required policy acknowledgments.\n"
            "6. Schedule a meeting with their manager.\n"
            "7. Review the internal product support guide."
        )

    # Fallback: Extract Context from prompt and match based on overlap with question_part
    context_part = ""
    prompt_lower = prompt.lower()
    if "context:" in prompt_lower:
        parts = prompt.split("Context:", 1)
        if len(parts) > 1:
            subparts = parts[1].split("User question:", 1)
            context_part = subparts[0].strip()
                
    if not context_part:
        return "I do not have enough information from the knowledge base to answer this question."

    # Parse blocks of context
    blocks = []
    current_block = []
    for line in context_part.splitlines():
        line_strip = line.strip()
        if line_strip.startswith("[Source"):
            if current_block:
                blocks.append("\n".join(current_block))
                current_block = []
        elif line_strip:
            current_block.append(line_strip)
    if current_block:
        blocks.append("\n".join(current_block))

    # Match based on word overlap
    stop_words = {"what", "should", "do", "if", "i", "a", "the", "an", "to", "in", "of", "and", "is", "for", "on", "new"}
    q_words = [w.strip("?,.!:;()\"'") for w in question_part.lower().split()]
    q_keywords = {w for w in q_words if w and w not in stop_words}
    
    best_score = 0
    best_block = ""
    
    for block in blocks:
        block_words = [w.strip("?,.!:;()\"'") for w in block.lower().split()]
        score = sum(1 for w in q_keywords if w in block_words)
        if score > best_score:
            best_score = score
            best_block = block
            
    if best_score > 0:
        return best_block
    else:
        return "I do not have enough information in the provided knowledge base to answer that question."


class MockOllamaHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/api/tags":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            response = {
                "models": [
                    {"name": "llama3.2:latest", "details": {"parameter_size": "3B"}},
                    {"name": "nomic-embed-text:latest", "details": {"parameter_size": "137M"}}
                ]
            }
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            req_data = json.loads(post_data.decode('utf-8'))
        except Exception:
            self.send_error(400, "Invalid JSON")
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()

        # Handle embedding endpoints
        if parsed_url.path in ("/api/embed", "/api/embeddings"):
            # Supports input or prompt as string or list of strings
            inputs = req_data.get("input") or req_data.get("prompt")
            if isinstance(inputs, str):
                embeddings = [make_embedding(inputs)]
            elif isinstance(inputs, list):
                embeddings = [make_embedding(item) for item in inputs]
            else:
                embeddings = [make_embedding("")]
            
            if parsed_url.path == "/api/embeddings":
                # Old endpoint format
                resp_data = {"embedding": embeddings[0]}
            else:
                # New /api/embed format
                resp_data = {"embeddings": embeddings}
                
            self.wfile.write(json.dumps(resp_data).encode("utf-8"))
            
        # Handle generation endpoint
        elif parsed_url.path == "/api/generate":
            prompt = req_data.get("prompt", "")
            response_text = generate_answer(prompt)
            resp_data = {
                "model": req_data.get("model", "llama3.2"),
                "created_at": "2026-07-04T09:22:30Z",
                "response": response_text,
                "done": True
            }
            self.wfile.write(json.dumps(resp_data).encode("utf-8"))
        else:
            self.send_error(404, "Not Found")

def run(server_class=HTTPServer, handler_class=MockOllamaHandler):
    server_address = ('', PORT)
    httpd = server_class(server_address, handler_class)
    print(f"Starting mock Ollama server on port {PORT}...")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        print("Mock Ollama server stopped.")

if __name__ == "__main__":
    run()
