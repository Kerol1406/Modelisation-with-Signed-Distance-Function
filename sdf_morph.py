"""
sdf_morph.py

Pipeline pour morphing SDF: chat -> éléphant

Usage:
    python sdf_morph.py --cat cat.png --elephant elephant.png --out out.mp4

Generate a video showing interpolation between two SDF's silhouettes

Dependances (see requirements.txt): numpy, matplotlib, scikit-image, imageio, opencv-python

"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from skimage import io, color, filters, morphology
from skimage.transform import resize
from scipy import ndimage as ndi
import imageio

def load_and_binarize(path, target_shape=None, blur_sigma=1.0, thresh=None):
    """
    Charge une image, la convertit en niveaux de gris, redimensionne et binarise pour obtenir la silhouette.
    Returns a boolean mask where True=open/foreground.
    """
    img = io.imread(path)
    if img.ndim == 3:
        img_gray = color.rgb2gray(img)
    else:
        img_gray = img.astype(float) / 255.0

    if target_shape is not None:
        # resize keeps values in [0,1]
        img_gray = resize(img_gray, target_shape, anti_aliasing=True)

    # Smooth to remove small artifacts
    if blur_sigma > 0:
        img_gray = ndi.gaussian_filter(img_gray, blur_sigma)

    if thresh is None:
        thresh = filters.threshold_otsu(img_gray)

    mask = img_gray < thresh  # assume silhouettes are dark on light background
    # Clean small objects and fill holes
    mask = morphology.remove_small_objects(mask, min_size=100)
    mask = morphology.remove_small_holes(mask, area_threshold=100)
    return mask


def signed_distance(mask):
    """
    Compute signed distance function from boolean mask.
    Inside (mask=True): negative distance, outside: positive distance.
    f(x, y) = -d((x, y), Omega) if (x, y) inside shape of animal's image 
              +d((x, y), Omega) if (x, y) not in
    """
    # distance to background for inside pixels (mask True)
    dist_out = ndi.distance_transform_edt(~mask)
    dist_in = ndi.distance_transform_edt(mask)
    sdf = dist_out - dist_in
    return sdf


def interpolate_sdfs(sdf1, sdf2, t):
    """
    Linear interpolation in SDF space: sdf = (1-t)*sdf1 + t*sdf2
    t in [0,1]
    """
    return (1 - t) * sdf1 + t * sdf2


def render_frame(sdf, contour_level=0.0, cmap_pos='Reds', cmap_neg='Blues', figsize=(6,6)):
    """
    Render SDF as a red/blue diverging map with contour overlay at zero level.
    Returns an RGB image (uint8) suitable for video frames.
    """
    # Normalize for color mapping: center at 0 with symmetric range
    vmax = np.max(np.abs(sdf))
    if vmax == 0:
        vmax = 1.0
    norm = plt.Normalize(-vmax, vmax)

    # Create a diverging colormap by combining two maps manually using matplotlib
    cmap = plt.cm.seismic  # simple diverging

    rgba = cmap(norm(sdf))  # HxWx4
    rgb = (rgba[..., :3] * 255).astype(np.uint8)

    # Overlay contour
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    ax.imshow(rgb)
    # Extract contours using skimage measure (matplotlib contour uses axes coords)
    CS = ax.contour(sdf, levels=[contour_level], colors='black', linewidths=1)
    ax.axis('off')
    fig.tight_layout(pad=0)

    # Render figure to numpy array using an off-screen Agg canvas
    canvas = FigureCanvas(fig)
    canvas.draw()
    # Try several methods to obtain RGB buffer depending on matplotlib backend/version
    try:
        # Preferred: direct RGB string
        buf = canvas.tostring_rgb()
        w, h = canvas.get_width_height()
        arr = np.frombuffer(buf, dtype=np.uint8)
        img = arr.reshape((h, w, 3))
    except Exception:
        try:
            # Fallback: print_to_buffer returns ARGB bytes and size
            buf, (w, h) = canvas.print_to_buffer()
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
            # Buffer is ARGB (A,R,G,B) per pixel; extract RGB channels
            img = arr[..., 1:4].copy()
        except Exception:
            # Last resort: tostring_argb -> convert ARGB to RGB
            try:
                buf = canvas.tostring_argb()
                w, h = canvas.get_width_height()
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
                img = arr[..., 1:4].copy()
            except Exception:
                # Give up with a blank image
                w, h = canvas.get_width_height()
                img = np.zeros((h, w, 3), dtype=np.uint8)
    plt.close(fig)
    return img


def make_video(cat_path, ele_path, out_path, frames=240, size=(512,512), tmp_dir=None, fps=24):
    """
    Full pipeline: load, binarize, compute SDFs, interpolate and render frames, write mp4.
    """
    if tmp_dir is None:
        tmp_dir = os.path.dirname(out_path)
        # If out_path has no directory (just a filename), dirname returns '' on Windows/Unix.
        # Use the current working directory in that case so os.makedirs won't fail.
        if not tmp_dir:
            tmp_dir = os.getcwd()
    os.makedirs(tmp_dir, exist_ok=True)

    print('Loading and binarizing images...')
    mask1 = load_and_binarize(cat_path, target_shape=size)
    mask2 = load_and_binarize(ele_path, target_shape=size)

    print('Computing signed distance functions...')
    sdf1 = signed_distance(mask1)
    sdf2 = signed_distance(mask2)

    # Prepare writer
    writer = imageio.get_writer(out_path, fps=fps, codec='libx264', quality=8)

    print('Rendering frames...')
    for i in range(frames):
        t = i / float(frames - 1)
        sdf_t = interpolate_sdfs(sdf1, sdf2, t)
        frame = render_frame(sdf_t, contour_level=0.0, figsize=(6,6))
        writer.append_data(frame)
        if i % 10 == 0:
            print(f'  frame {i+1}/{frames} (t={t:.2f})')
    writer.close()
    print('Video written to', out_path)


def main():
    parser = argparse.ArgumentParser(description='SDF morphing between two silhouette images.')
    parser.add_argument('--cat', required=True, help='chat.png')
    parser.add_argument('--elephant', required=True, help='elephant.png')
    parser.add_argument('--out', default='sdf_morph2.mp4', help='Output video path')
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--size', type=int, nargs=2, default=[512,512])
    parser.add_argument('--fps', type=int, default=24)
    args = parser.parse_args()

    make_video(args.cat, args.elephant, args.out, frames=args.frames, size=tuple(args.size), fps=args.fps)


if __name__ == '__main__':
    main()