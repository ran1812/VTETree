import io

import cv2
import gradio as gr

# Gradio 4 API schema compatibility with newer Pydantic boolean schemas.
import gradio_client.utils as _schema_utils
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

_original_schema_type = _schema_utils._json_schema_to_python_type


def _compatible_schema_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any" if schema else "None"
    return _original_schema_type(schema, defs)


_schema_utils._json_schema_to_python_type = _compatible_schema_type


def prepare_1to1_axes(image, dpi=100):
    """创建与图像像素 1:1 对齐的 Figure + Axes"""
    h, w = image.shape[:2]
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, frameon=False)
    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])  # 占满整个画布
    ax.set_axis_off()
    fig.add_axes(ax)
    return fig, ax


def show_anns(image, anns, borders=True):
    sorted_anns = sorted(anns, key=(lambda x: x["area"]), reverse=True)
    fig, ax = prepare_1to1_axes(image)  # 1:1 axes
    ax.imshow(image)

    if len(anns) == 0:
        return fig  # 返回这次的 figure

    img = np.ones(
        (
            sorted_anns[0]["segmentation"].shape[0],
            sorted_anns[0]["segmentation"].shape[1],
            4,
        )
    )
    img[:, :, 3] = 0
    print(img.shape)
    for ann in sorted_anns:
        m = ann["segmentation"]
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask
        if borders:
            contours, _ = cv2.findContours(
                m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            # Try to smooth contours
            contours = [
                cv2.approxPolyDP(contour, epsilon=0.01, closed=True)
                for contour in contours
            ]
            cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1)
    ax.imshow(img)


def show_mask(mask, ax, random_color=False, borders=True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Try to smooth contours
        contours = [
            cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours
        ]
        mask_image = cv2.drawContours(
            mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2
        )
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(
        pos_points[:, 0],
        pos_points[:, 1],
        color="green",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )
    ax.scatter(
        neg_points[:, 0],
        neg_points[:, 1],
        color="red",
        marker="*",
        s=marker_size,
        edgecolor="white",
        linewidth=1.25,
    )


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(
        plt.Rectangle((x0, y0), w, h, edgecolor="green", facecolor=(0, 0, 0, 0), lw=2)
    )


def show_masks(
    image,
    masks,
    scores,
    point_coords=None,
    box_coords=None,
    input_labels=None,
    borders=True,
):
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            # boxes
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i + 1}, Score: {score:.3f}", fontsize=18)
        plt.axis("off")
        plt.show()


def savefig_to_pil(fig=None):
    if fig is None:
        fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)
    buf.seek(0)
    return Image.open(buf)


sam2_checkpoint = "checkpoints/sam2.1_hiera_base_plus.pt"
sam2_model_cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"

sam2 = build_sam2(
    sam2_model_cfg, sam2_checkpoint, device="cuda", apply_postprocessing=False
)
sam2_predictor = SAM2ImagePredictor(sam2)
mask_generator = SAM2AutomaticMaskGenerator(sam2)


def segment(
    image_path, sam_inpt_pts=None, sam_inpt_label=None, sam_inpt_box=None, label=None
):
    image = Image.open(image_path)
    image = np.array(image.convert("RGB"))
    print(image)
    if label == "all":
        masks = mask_generator.generate(image)

        fig = show_anns(image, masks)
        plt.axis("off")
        annotated_pil_image = savefig_to_pil()
        return annotated_pil_image

    if label == "label":
        boxes = np.array(sam_inpt_box) if sam_inpt_box is not None else None
        points = np.array(sam_inpt_pts) if sam_inpt_pts is not None else None
        labels = np.array(sam_inpt_label) if sam_inpt_label is not None else None

        sam2_predictor.set_image(image)
        masks, scores, _ = sam2_predictor.predict(
            point_coords=points,
            point_labels=labels,
            box=boxes,
            multimask_output=False,
        )
        if len(masks.shape) == 3:
            masks = np.expand_dims(masks, 0)

        fig, ax = prepare_1to1_axes(image)  # 1:1 axes
        ax.imshow(image)
        for mask in masks:
            show_mask(mask.squeeze(0), plt.gca(), random_color=True)
        if boxes is not None:
            for box in boxes:
                show_box(box, plt.gca())
        if points is not None:
            show_points(points, labels, plt.gca())
        plt.axis("off")
        annotated_pil_image = savefig_to_pil()
        return annotated_pil_image


demo = gr.Interface(
    fn=segment,
    inputs=[
        gr.Image(type="filepath"),
        gr.JSON(label="sam_inpt_pts"),
        gr.JSON(label="sam_inpt_label"),
        gr.JSON(label="sam_inpt_box"),
        "text",
    ],
    outputs=[gr.Image(type="pil")],
)

demo.launch(share=False, server_name="localhost", server_port=18080)
