import torch
import numpy as np
import matplotlib.pyplot as plt

from cellpose import models, io, plot


use_gpu = torch.cuda.is_available()

model = models.Cellpose(
    gpu=use_gpu,
    model_type="cyto2"
)


image_path = "testis.png"

image = io.imread(image_path)

print("Image shape:", image.shape)


masks, flows, styles, diams = model.eval(
    image,
    diameter=None,
    channels=[0, 0]
)

print("Cells detected:", int(masks.max()))


fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image)
axes[0].set_title("Original Histology Image")

axes[1].imshow(masks, cmap="nipy_spectral")
axes[1].set_title("Cell Segmentation Masks")

outlines = plot.outlines_list(masks)

axes[2].imshow(image)

for outline in outlines:
    axes[2].plot(
        outline[:, 0],
        outline[:, 1],
        color="red",
        linewidth=0.7
    )

axes[2].set_title("Detected Cell Boundaries")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()