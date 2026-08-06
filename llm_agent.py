import os
from dotenv import load_dotenv, find_dotenv
from google import genai

# Find .env even if inside Flower's build directory
load_dotenv(find_dotenv(usecwd=True))

class AgenticOptimizer:
    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("[Agent Warning] GEMINI_API_KEY not found in environment!")
            self.client = None
        else:
            self.client = genai.Client(api_key=api_key)
        self.current_lr = 0.01  # Initial Learning Rate

    def reason(self, round_num, loss_history):
        if len(loss_history) < 2 or not self.client:
            return self.current_lr
        
        prompt = f"""
        You are an AI optimizing a Federated Learning IoT network training an LSTM on Human Activity Data.
        Current round: {round_num}
        Loss history over past rounds: {loss_history}.
        Current learning rate: {self.current_lr}.
        
        Analyze the loss curve. 
        - If it is stagnating, slightly boost the LR.
        - If it is diverging (loss increasing), cut the LR in half.
        - If it is converging smoothly, maintain or slightly decay the LR.
        
        Respond ONLY with a single float representing the new learning rate. Do not include any other text, reasoning, or markdown formatting.
        """
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            new_lr = float(response.text.strip())
            self.current_lr = new_lr
            print(f"[Agent] Evaluated history. Adjusted LR to: {self.current_lr}")
            return new_lr
        except Exception as e:
            print(f"[Agent Error] Falling back to default LR. Error: {e}")
            return self.current_lr