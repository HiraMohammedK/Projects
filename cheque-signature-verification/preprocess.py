import cv2
import numpy as np
from sklearn.cluster import KMeans
def preprocess_for_model(processed_np):
    if len(processed_np.shape) == 3:
        gray = cv2.cvtColor(processed_np, cv2.COLOR_BGR2GRAY)
    else:
        gray = processed_np.copy()

    norm = gray / 255.0
    coords = np.column_stack(np.where(norm < 0.98))

    if coords.size == 0:
        raise ValueError("No signature pixels found.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = gray[y_min:y_max+1, x_min:x_max+1]

    image = Image.fromarray(cropped)
    image.thumbnail((224, 224), Image.LANCZOS)

    new_image = Image.new("L", (224, 224), color=255)
    paste_x = (224 - image.size[0]) // 2
    paste_y = (224 - image.size[1]) // 2
    new_image.paste(image, (paste_x, paste_y))

    tensor = transforms.ToTensor()(new_image)
    tensor = tensor.repeat(3, 1, 1)
    tensor = transforms.Normalize([0.5]*3, [0.5]*3)(tensor)
    return tensor
def auto_convert_to_cedar_style(image_path, n_colors=2, threshold=40):
    # Step 1: Load and convert image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Failed to load image.")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image_rgb.reshape((-1, 3))

    # Step 2: KMeans to detect foreground & background colors
    resized = cv2.resize(image_rgb, (200, 200))
    kmeans = KMeans(n_clusters=n_colors, random_state=42)
    kmeans.fit(resized.reshape((-1, 3)))
    _, counts = np.unique(kmeans.labels_, return_counts=True)
    sorted_idx = np.argsort(counts)[::-1]
    dominant_colors = kmeans.cluster_centers_[sorted_idx]
    bg_color = dominant_colors[0]
    fg_color = dominant_colors[1] if len(dominant_colors) > 1 else bg_color

    # Step 3: Distance calculation and recoloring
    dist_to_fg = np.linalg.norm(pixels - fg_color, axis=1)
    dist_to_bg = np.linalg.norm(pixels - bg_color, axis=1)

    # Apply threshold: Only color as foreground if fg is significantly closer than bg
    new_img = np.ones_like(pixels) * 253  # Background: CEDAR-style white
    mask = (dist_to_fg + threshold < dist_to_bg)
    new_img[mask] = [80,80,80]  # Foreground: CEDAR-style dark gray

    # Reshape and save
    cedar_image = new_img.reshape(image_rgb.shape)
    cedar_bgr = cv2.cvtColor(cedar_image.astype('uint8'), cv2.COLOR_RGB2BGR)
    dst = cv2.fastNlMeansDenoisingColored(cedar_bgr,None,30,30,7,41)
    return dst
    # cv2.imwrite(output_path, cedar_bgr)
    # print(f"Saved CEDAR-style image to: {output_path}")
# auto_convert_to_cedar_style("/content/forg1.png")