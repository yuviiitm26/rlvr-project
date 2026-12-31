"""
HuggingFace LLM Interface for RLVR.

Integrates Unsloth-optimized open-source models (like Qwen2.5) with our
Multi-Turn MDP. Implements the LLMInterface protocol.
"""

import threading
import torch
from typing import List, Dict
from transformers import PreTrainedModel, PreTrainedTokenizer

class HuggingFaceLLM:
    """
    Real language model implementation for the RLVR MDP loop.
    
    Wraps a HuggingFace/Unsloth model to generate code and reasoning
    in response to the MDP's conversation history.
    """
    
    def __init__(
        self, 
        model: PreTrainedModel, 
        tokenizer: PreTrainedTokenizer,
        max_new_tokens: int = 512,
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_input_length: int = 3072,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.max_input_length = max_input_length
        self.gen_lock = threading.Lock()
        
        # Ensure we're in inference mode for MDP generation
        self.model.eval()

    @torch.no_grad()
    def generate(self, messages: List[Dict[str, str]], force_prefix: str = None) -> str:
        """
        Generate a response given a conversation history.
        
        Args:
            messages: List of dicts with 'role' and 'content'.
            force_prefix: Optional string to append to the prompt to force the model
                          to start generating with a specific prefix (e.g. "<think>\n").
            
        Returns:
            The generated response string.
        """
        # Apply the chat template (Qwen2.5 / ChatML format)
        # Note: We append the force_prefix below to kickstart reasoning.
        prompt = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        if force_prefix:
            prompt += force_prefix
            
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length
        ).to(self.model.device)
        
        do_sample = self.temperature > 0.0
        
        # Generate completion (locked for thread safety with Accelerate hooks)
        with self.gen_lock:
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                max_length=None,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True  # Important for fast inference during RL
            )
        
        # Extract only the newly generated tokens
        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        
        response = self.tokenizer.decode(
            generated_tokens, 
            skip_special_tokens=True
        )
        
        if force_prefix:
            response = force_prefix + response
            
        return response.strip()

    @torch.no_grad()
    def generate_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        force_prefix: str = None,
    ) -> List[str]:
        """
        Generate responses for a batch of conversation histories in a single
        forward/generate pass (typically used for Turn-1 GRPO rollouts).

        Temporarily switches tokenizer.padding_side to 'left' for causal LM
        batched decoding and restores the original padding side afterward.
        """
        if not messages_list:
            return []
        if len(messages_list) == 1:
            return [self.generate(messages_list[0], force_prefix=force_prefix)]

        prompts = []
        for messages in messages_list:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if force_prefix:
                prompt += force_prefix
            prompts.append(prompt)

        do_sample = self.temperature > 0.0
        pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_length,
            ).to(self.model.device)

            with self.gen_lock:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    max_length=None,
                    temperature=self.temperature if do_sample else None,
                    top_p=self.top_p if do_sample else None,
                    do_sample=do_sample,
                    pad_token_id=pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
        finally:
            self.tokenizer.padding_side = orig_padding_side

        input_length = inputs.input_ids.shape[1]
        responses: List[str] = []
        for seq in outputs:
            generated_tokens = seq[input_length:]
            text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            if force_prefix:
                text = force_prefix + text
            responses.append(text.strip())

        return responses
