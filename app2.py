import torch
import torch.nn as nn
import gradio as gr
from torchvision import transforms
from PIL import Image
from timm.models.vision_transformer import Block

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Match mae_training.ipynb config
IMAGE_SIZE = 224
PATCH_SIZE = 16


def patchify(imgs, patch_size=16):
    p = patch_size
    B, C, H, W = imgs.shape

    patches = imgs.reshape(B, C, H // p, p, W // p, p)
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(B, -1, p * p * C)

    return patches


def unpatchify(patches, patch_size=16):
    B, N, D = patches.shape
    h = w = int(N ** 0.5)

    patches = patches.reshape(B, h, w, 3, patch_size, patch_size)
    patches = patches.permute(0, 3, 1, 4, 2, 5)

    imgs = patches.reshape(B, 3, h * patch_size, w * patch_size)

    return imgs


def random_masking(x, mask_ratio=0.75):
    B, N, D = x.shape
    len_keep = int(N * (1 - mask_ratio))

    noise = torch.rand(B, N, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    x_masked = torch.gather(
        x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, D)
    )

    mask = torch.ones([B, N], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)

    return x_masked, mask, ids_restore


class MAE(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        embed_dim=512,
        encoder_depth=6,
        decoder_dim=256,
    ):
        super().__init__()

        self.patch_embed = nn.Conv2d(
            3,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        num_patches = (img_size // patch_size) ** 2

        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches, embed_dim)
        )

        self.encoder = nn.ModuleList(
            [Block(embed_dim, 8) for _ in range(encoder_depth)]
        )

        self.encoder_norm = nn.LayerNorm(embed_dim)

        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)

        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, decoder_dim)
        )

        self.decoder_pos = nn.Parameter(
            torch.randn(1, num_patches, decoder_dim)
        )

        self.decoder = nn.ModuleList(
            [Block(decoder_dim, 8) for _ in range(4)]
        )

        self.decoder_norm = nn.LayerNorm(decoder_dim)

        self.head = nn.Linear(
            decoder_dim,
            patch_size * patch_size * 3,
        )

    def forward(self, imgs):
        x = self.patch_embed(imgs)
        x = x.flatten(2).transpose(1, 2)

        x = x + self.pos_embed

        x_masked, mask, ids_restore = random_masking(x)

        for blk in self.encoder:
            x_masked = blk(x_masked)

        x_masked = self.encoder_norm(x_masked)

        x = self.decoder_embed(x_masked)

        B, L, D = x.shape
        N = ids_restore.shape[1]

        mask_tokens = self.mask_token.repeat(B, N - L, 1)

        x_ = torch.cat([x, mask_tokens], dim=1)

        x_ = torch.gather(
            x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, D)
        )

        x_ = x_ + self.decoder_pos

        for blk in self.decoder:
            x_ = blk(x_)

        x_ = self.decoder_norm(x_)

        pred = self.head(x_)

        return pred, mask


# Load the trained MAE weights from mae_training.ipynb
model = MAE()
model.load_state_dict(
    torch.load("mae_model.pth", map_location=DEVICE)
)
model.to(DEVICE)
model.eval()

transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
)


def reconstruct(img, mask_ratio):
    # Same reconstruction logic as in the notebook (mask_ratio currently unused)
    x = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred, mask = model(x)

    pred = pred.cpu()
    mask = mask.cpu()
    original = x.cpu()

    patches = patchify(original, patch_size=PATCH_SIZE)

    mask = mask.unsqueeze(-1).repeat(
        1, 1, PATCH_SIZE * PATCH_SIZE * 3
    )

    combined = patches * (1 - mask) + pred * mask

    final = unpatchify(combined, patch_size=PATCH_SIZE)
    final = torch.clamp(final, 0, 1)

    # convert for Gradio display
    final_img = final[0].permute(1, 2, 0).numpy()
    final_img = (final_img * 255).astype("uint8")

    return final_img


interface = gr.Interface(
    fn=reconstruct,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Slider(0.1, 0.9, value=0.75, step=0.05, label="Mask Ratio"),
    ],
    outputs=gr.Image(label="Reconstructed Image"),
    title="Masked Autoencoder Image Reconstruction",
    description="Upload an image and the MAE model will reconstruct masked patches.",
)

interface.launch()