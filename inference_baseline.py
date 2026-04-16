import argparse
import os
import torch
from diffusers import StableDiffusion3Pipeline

def main():
    parser = argparse.ArgumentParser(description="Run baseline inference on SD3 model (no pruning)")
    parser.add_argument('--model_path', type=str, default="/gpfs/data/fs72923/tang/projects/model/sd3_medium", help='Path to the text-to-image model')
    parser.add_argument('--prompt', type=str, default="detailed pen and ink drawing of a massive complex alien space ship above a farm in the middle of nowhere.", help='Prompt for generation')
    parser.add_argument('--seed', type=int, default=42, help='Seed for generation')
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--height", type=int, default=1024, help="Height of the image")
    parser.add_argument("--width", type=int, default=1024, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--save_path", type=str, default="./baseline_output.png", help="Path to save the generated image")
    parser.add_argument("--print_structure", action="store_true", help="Print model structure and exit")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.model_path} on {device}...")
    
    # Load the base model without any modifications
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16
    )
    pipe = pipe.to(device)

    if args.print_structure:
        print("\n" + "="*60)
        print("SD3 Transformer Structure")
        print("="*60)
        print(pipe.transformer)
        total_params = sum(p.numel() for p in pipe.transformer.parameters())
        trainable_params = sum(p.numel() for p in pipe.transformer.parameters() if p.requires_grad)
        print(f"\nTotal parameters:     {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Model size (FP16):    {total_params * 2 / 1024**3:.2f} GB")
        print("="*60)
        return

    print(f"Generating image with prompt: '{args.prompt}'")
    print("This might take a moment...")
    
    generator = torch.Generator(device).manual_seed(args.seed)
    
    # Run inference pipeline
    with torch.no_grad():
        image = pipe(
            prompt=args.prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator
        ).images[0] 
        
    # Ensure directory exists
    save_dir = os.path.dirname(os.path.abspath(args.save_path))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
    image.save(args.save_path)
    print(f"Successfully saved generated image to {args.save_path}")

if __name__ == '__main__':
    main()
