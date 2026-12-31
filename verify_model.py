import re
MODEL_ID="Salesforce/blip-itm-base-coco"
REV="bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c"

class Verifier:
    def __init__(self, device):
        import torch
        from transformers import BlipProcessor, BlipForImageTextRetrieval
        self.torch = torch
        self.device = device
        self.processor = BlipProcessor.from_pretrained(MODEL_ID, revision=REV)
        self.model = BlipForImageTextRetrieval.from_pretrained(MODEL_ID, revision=REV).eval().to(device)

    def scores(self, text, images):
        caption = re.sub(r"^(?:find|show|locate)(?: me)?\s+", "", text.strip(), flags=re.I)
        # Logit difference for match vs non-match, before softmax.
        batch = self.processor(images=images, text=[caption or text]*len(images),
                               padding=True, truncation=True, max_length=64,
                               return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**batch, use_itm_head=True).itm_score.float()
            return (logits[:,1]-logits[:,0]).cpu().tolist()
