import os
from typing import Optional

import torch

from transformers.trainer import Trainer
from transformers.integrations import is_deepspeed_zero3_enabled
from peft import get_peft_model_state_dict, PeftModel

import logging
logger = logging.getLogger(__name__)


class RerankerTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super(RerankerTrainer, self).__init__(*args, **kwargs)


    # def _save(self, output_dir: Optional[str] = None, state_dict=None):
    #     output_dir = output_dir if output_dir is not None else self.args.output_dir
    #     os.makedirs(output_dir, exist_ok=True)
    #     logger.info("Saving model checkpoint to %s", output_dir)
    
    #     if is_deepspeed_zero3_enabled():
    #         # CRITICAL: Gather the full state dict from all GPUs first
    #         import deepspeed
            
    #         # Get the DeepSpeed engine
    #         if hasattr(self.model, 'hf_model'):
    #             model_to_save = self.model.hf_model
    #         else:
    #             model_to_save = self.model
            
    #         # Use DeepSpeed's state dict gathering (this consolidates sharded params)
    #         with deepspeed.zero.GatheredParameters(list(model_to_save.parameters()), modifier_rank=0):
    #             if self.args.process_index == 0:
    #                 # Only rank 0 should save
                    
    #                 # Get full state dict (now gathered)
    #                 if state_dict is None:
    #                     state_dict = self.model.state_dict()
                    
    #                 #print("State dict keys:", list(state_dict.keys())[:10])
    #                 #print("State dict sample shapes:", [(k, v.shape) for k, v in list(state_dict.items())[:5]])
                    
    #                 # Remove prefix if exists
    #                 prefix = 'hf_model.'
    #                 if all(k.startswith(prefix) or k == "target_label" for k in state_dict.keys()):
    #                     state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k != "target_label"}
                    
    #                 # Extract LoRA weights
    #                 lora_state_dict = get_peft_model_state_dict(model_to_save, state_dict)
                    
    #                 #print("LoRA state dict keys:", list(lora_state_dict.keys())[:10])
    #                 #print("LoRA state dict sample shapes:", [(k, v.shape) for k, v in list(lora_state_dict.items())[:5]])
                    
    #                 # Save LoRA adapters using PEFT's save method (handles metadata correctly)
    #                 model_to_save.save_pretrained(
    #                     output_dir,
    #                     state_dict=lora_state_dict,
    #                     safe_serialization=True
    #                 )
                    
    #                 # Optionally save full state dict for debugging
    #                 torch.save(lora_state_dict, os.path.join(output_dir, "adapter_model.bin"))
    #                 torch.save(state_dict, os.path.join(output_dir, "full_model.bin"))
                    
    #                 print(f"Saved adapter model at {output_dir}")
            
    #         # Ensure all processes wait
    #         if torch.distributed.is_initialized():
    #             torch.distributed.barrier()
        
    #     else:
    #         # Non-DeepSpeed or non-Zero3 path
    #         self.model.save(output_dir)
            
    #         if self.args.process_index == 0:
    #             if state_dict is None:
    #                 state_dict = self.model.state_dict()
                
    #             prefix = 'hf_model.'
    #             if all(k.startswith(prefix) or k == "target_label" for k in state_dict.keys()):
    #                 state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k != "target_label"}
                
    #             lora_state_dict = get_peft_model_state_dict(self.model.hf_model, state_dict)
                
    #             self.model.hf_model.save_pretrained(output_dir, safe_serialization=True)
    #             torch.save(lora_state_dict, os.path.join(output_dir, "adapter_model.bin"))
                
    #             print(f"Saved adapter model at {output_dir}")

    

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)

        model_to_save = self.model.hf_model

        if is_deepspeed_zero3_enabled():
            import deepspeed

            # ZeRO-3 shards parameters across GPUs — gather the full tensors onto
            # rank 0 before writing anything to disk
            with deepspeed.zero.GatheredParameters(list(model_to_save.parameters()), modifier_rank=0):
                if self.args.process_index == 0:
                    full_state_dict = model_to_save.state_dict()

                    if isinstance(model_to_save, PeftModel):
                        # LoRA / PEFT prompt tuning: persist only the adapter
                        adapter_state_dict = get_peft_model_state_dict(model_to_save, full_state_dict)
                        model_to_save.save_pretrained(
                            output_dir, state_dict=adapter_state_dict, safe_serialization=True
                        )
                    else:
                        # embedding_tuning (and plain full fine-tuning): the trainable
                        # subset lives inside the base model itself, so save everything
                        model_to_save.save_pretrained(
                            output_dir, state_dict=full_state_dict, safe_serialization=True
                        )
                    logger.info(f"Saved model at {output_dir}")

            if torch.distributed.is_initialized():
                torch.distributed.barrier()

        else:
            # non-ZeRO3 path — self.model.save() already calls
            # self.hf_model.save_pretrained(output_dir), which writes the full
            # model correctly for embedding_tuning without any extra work
            self.model.save(output_dir)


    # def compute_loss(self, model, inputs):
    #     return model(inputs).loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss
