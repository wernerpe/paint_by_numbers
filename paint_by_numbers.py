#!/usr/bin/env python3
"""
Paint-by-Numbers Generator
Converts an image into a paint-by-numbers template with numbered regions.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from scipy import ndimage
from skimage.segmentation import slic
from skimage import color, feature
import argparse
from pathlib import Path


def load_and_resize_image(image_path, max_size=800, blur_radius=0):
    """Load image and resize if needed to keep processing reasonable."""
    img = Image.open(image_path).convert('RGB')

    # Resize if too large
    width, height = img.size
    if max(width, height) > max_size:
        ratio = max_size / max(width, height)
        new_size = (int(width * ratio), int(height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        print(f"Resized image to {new_size}")

    # Apply blur to smooth out noise and small details
    if blur_radius > 0:
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        print(f"Applied blur with radius {blur_radius}")

    return img


def quantize_colors(img, n_colors=16, n_superpixels=1000, use_superpixels=True,
                    preserve_details=True, n_detail_colors=4):
    """
    Reduce image to n_colors using k-means clustering.

    If use_superpixels=True, uses SLIC superpixel segmentation first to create
    edge-respecting regions, then applies k-means to superpixel colors.
    This preserves sharp edges while simplifying uniform regions.

    If preserve_details=True, reserves some colors for high-edge-density regions
    (eyes, details, accessories) to prevent important small features from being lost.

    Returns the quantized image and the color palette.
    """
    print(f"Quantizing to {n_colors} colors...")

    # Convert image to array
    img_array = np.array(img)
    height, width = img_array.shape[:2]

    if use_superpixels:
        print(f"Creating {n_superpixels} superpixels (edge-preserving segmentation)...")

        # SLIC creates edge-respecting regions
        segments = slic(img_array, n_segments=n_superpixels, compactness=10,
                       sigma=1, start_label=0)

        # Calculate average color for each superpixel
        n_segments = segments.max() + 1
        superpixel_colors = np.zeros((n_segments, 3))
        superpixel_sizes = np.zeros(n_segments)

        for i in range(n_segments):
            mask = segments == i
            superpixel_colors[i] = img_array[mask].mean(axis=0)
            superpixel_sizes[i] = mask.sum()

        if preserve_details:
            # Detect important regions: edges, high saturation, extreme brightness
            print(f"Preserving {n_detail_colors} colors for important details (eyes, accessories, etc.)...")
            gray = np.mean(img_array, axis=2)
            edges = feature.canny(gray, sigma=2)

            # Calculate HSV for saturation detection
            img_hsv = color.rgb2hsv(img_array)
            saturation = img_hsv[:, :, 1]
            value = img_hsv[:, :, 2]

            # Calculate metrics for each superpixel
            edge_density = np.zeros(n_segments)
            avg_saturation = np.zeros(n_segments)
            avg_value = np.zeros(n_segments)

            for i in range(n_segments):
                mask = segments == i
                edge_density[i] = edges[mask].sum() / superpixel_sizes[i]
                avg_saturation[i] = saturation[mask].mean()
                avg_value[i] = value[mask].mean()

            # Normalize metrics to 0-1 range
            edge_norm = (edge_density - edge_density.min()) / (edge_density.max() - edge_density.min() + 1e-8)
            sat_norm = (avg_saturation - avg_saturation.min()) / (avg_saturation.max() - avg_saturation.min() + 1e-8)

            # High value (bright whites) or low value (dark details)
            value_extremity = np.abs(avg_value - 0.5) * 2  # 0 at middle, 1 at extremes

            # Small size (potential important details like tags, eyes)
            size_score = 1 / (superpixel_sizes / superpixel_sizes.mean() + 1)

            # Combined importance score
            # Prioritize: edges, high saturation (reds, etc), extreme brightness, small size
            detail_score = (edge_norm * 0.3 +
                          sat_norm * 0.3 +      # High saturation (red harness, etc)
                          value_extremity * 0.25 +  # Very bright or very dark
                          size_score * 0.15)    # Small details

            detail_threshold = np.percentile(detail_score, 85)  # Top 15%
            detail_mask = detail_score >= detail_threshold

            # Get colors from detail regions
            detail_colors = superpixel_colors[detail_mask]

            if len(detail_colors) > 0:
                # Cluster detail colors separately to get n_detail_colors
                n_detail = min(n_detail_colors, len(detail_colors))
                if n_detail > 0:
                    detail_kmeans = KMeans(n_clusters=n_detail, random_state=42, n_init=10)
                    detail_kmeans.fit(detail_colors)
                    preserved_colors = detail_kmeans.cluster_centers_

                    # Use remaining color budget for general colors
                    n_general_colors = n_colors - n_detail
                    if n_general_colors > 0:
                        general_kmeans = KMeans(n_clusters=n_general_colors, random_state=42, n_init=10)
                        general_kmeans.fit(superpixel_colors)
                        general_colors = general_kmeans.cluster_centers_

                        # Combine detail and general colors
                        all_colors = np.vstack([preserved_colors, general_colors])
                    else:
                        all_colors = preserved_colors
                else:
                    # Fallback to regular k-means
                    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
                    kmeans.fit(superpixel_colors)
                    all_colors = kmeans.cluster_centers_
            else:
                # Fallback to regular k-means
                kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
                kmeans.fit(superpixel_colors)
                all_colors = kmeans.cluster_centers_

            # Assign each superpixel to nearest color in combined palette
            from scipy.spatial.distance import cdist
            distances = cdist(superpixel_colors, all_colors)
            superpixel_labels = np.argmin(distances, axis=1)
            colors = all_colors
        else:
            # Apply k-means to superpixel colors (not individual pixels)
            kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
            superpixel_labels = kmeans.fit_predict(superpixel_colors)
            colors = kmeans.cluster_centers_

        # Map each pixel to its superpixel's color
        label_array = superpixel_labels[segments]

    else:
        # Original method: k-means on individual pixels
        pixels = img_array.reshape(-1, 3)

        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)

        colors = kmeans.cluster_centers_.astype(int)
        label_array = labels.reshape(height, width)

    # Create quantized image
    colors = colors.astype(int)
    quantized = colors[label_array].reshape(height, width, 3)
    quantized_img = Image.fromarray(quantized.astype('uint8'))

    return quantized_img, colors, label_array


def find_regions(label_array):
    """
    Find connected regions for each color label.
    Returns a list of (label, region_mask) tuples.
    """
    print("Finding connected regions...")
    regions = []
    
    unique_labels = np.unique(label_array)
    
    for label in unique_labels:
        # Create binary mask for this color
        mask = (label_array == label)
        
        # Find connected components
        labeled_mask, num_features = ndimage.label(mask)
        
        # Store each connected component as a separate region
        for region_id in range(1, num_features + 1):
            region_mask = (labeled_mask == region_id)
            regions.append((label, region_mask))
    
    print(f"Found {len(regions)} regions")
    return regions


def find_region_center(region_mask):
    """
    Find a good position for placing a number in the region.
    Uses the centroid of the region.
    """
    coords = np.argwhere(region_mask)
    if len(coords) == 0:
        return None
    
    center_y, center_x = coords.mean(axis=0)
    return (int(center_x), int(center_y))


def create_outline_image(img_shape, regions, colors, min_region_size=100):
    """
    Create the outline/numbered canvas image.
    """
    print("Creating outline image with numbers...")
    height, width = img_shape[:2]
    
    # Create white canvas
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    
    # Try to use a nice font, fall back to default if not available
    # Scale font size based on image size
    font_size = max(12, int(min(width, height) / 50))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    # Draw region outlines and numbers
    region_count = 0
    label_to_number = {}
    
    for color_label, region_mask in regions:
        region_size = np.sum(region_mask)
        
        # Skip very small regions
        if region_size < min_region_size:
            continue
        
        # Assign a number to this color if we haven't yet
        if color_label not in label_to_number:
            region_count += 1
            label_to_number[color_label] = region_count
        
        number = label_to_number[color_label]
        
        # Find edges of this region
        # Dilate and subtract to find boundaries
        dilated = ndimage.binary_dilation(region_mask)
        edges = dilated & ~region_mask
        
        # Draw edges in black
        edge_coords = np.argwhere(edges)
        for y, x in edge_coords:
            canvas.putpixel((x, y), (0, 0, 0))
        
        # Place number at region center
        center = find_region_center(region_mask)
        if center and region_size >= min_region_size:  # Label all regions that weren't filtered out
            text = str(number)
            # Get text size for centering
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            text_x = center[0] - text_width // 2
            text_y = center[1] - text_height // 2
            
            # Draw text with white background for visibility
            padding = 2
            draw.rectangle(
                [text_x - padding, text_y - padding, 
                 text_x + text_width + padding, text_y + text_height + padding],
                fill='white'
            )
            draw.text((text_x, text_y), text, fill='black', font=font)
    
    return canvas, label_to_number


def create_color_reference(colors, label_to_number):
    """
    Create a color reference sheet showing number -> color mapping.
    """
    print("Creating color reference sheet...")
    
    # Sort by number
    sorted_items = sorted(label_to_number.items(), key=lambda x: x[1])
    
    # Create reference image
    swatch_size = 60
    padding = 10
    text_width = 200
    
    n_colors = len(sorted_items)
    ref_height = n_colors * (swatch_size + padding) + padding
    ref_width = swatch_size + text_width + 3 * padding
    
    reference = Image.new('RGB', (ref_width, ref_height), 'white')
    draw = ImageDraw.Draw(reference)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    y = padding
    for color_label, number in sorted_items:
        color = colors[color_label]
        
        # Draw color swatch
        x = padding
        draw.rectangle(
            [x, y, x + swatch_size, y + swatch_size],
            fill=tuple(color),
            outline='black',
            width=2
        )
        
        # Draw number and RGB values
        text_x = x + swatch_size + padding
        text = f"#{number}: RGB({color[0]}, {color[1]}, {color[2]})"
        draw.text((text_x, y + swatch_size//2 - 10), text, fill='black', font=font)
        
        y += swatch_size + padding
    
    return reference


def main():
    parser = argparse.ArgumentParser(description='Generate paint-by-numbers from an image')
    parser.add_argument('input_image', help='Path to input image')
    parser.add_argument('--colors', type=int, default=16, help='Number of colors (default: 16)')
    parser.add_argument('--min-region-size', type=int, default=100,
                       help='Minimum region size in pixels (default: 100)')
    parser.add_argument('--max-size', type=int, default=800,
                       help='Maximum image dimension in pixels (default: 800)')
    parser.add_argument('--superpixels', type=int, default=1000,
                       help='Number of superpixels for edge-preserving segmentation (default: 1000)')
    parser.add_argument('--no-superpixels', action='store_true',
                       help='Disable superpixel segmentation (use direct k-means)')
    parser.add_argument('--detail-colors', type=int, default=4,
                       help='Number of colors to preserve for details like eyes, accessories (default: 4)')
    parser.add_argument('--no-detail-preservation', action='store_true',
                       help='Disable detail preservation (may lose small important features)')
    parser.add_argument('--output-dir', default='output', help='Output directory')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load image
    print(f"Loading image: {args.input_image}")
    img = load_and_resize_image(args.input_image, args.max_size)

    # Quantize colors
    quantized_img, colors, label_array = quantize_colors(
        img, args.colors, args.superpixels, not args.no_superpixels,
        not args.no_detail_preservation, args.detail_colors
    )
    quantized_img.save(output_dir / 'quantized.png')
    print(f"Saved quantized image")
    
    # Find regions
    regions = find_regions(label_array)
    
    # Create outline/numbered canvas
    canvas, label_to_number = create_outline_image(
        img.size[::-1], regions, colors, args.min_region_size
    )
    canvas.save(output_dir / 'canvas_outline.png')
    print(f"Saved canvas outline")
    
    # Create color reference
    reference = create_color_reference(colors, label_to_number)
    reference.save(output_dir / 'color_reference.png')
    print(f"Saved color reference")
    
    print(f"\nDone! Check the '{output_dir}' directory for:")
    print("  - canvas_outline.png: The template to paint")
    print("  - color_reference.png: Color guide with numbers")
    print("  - quantized.png: Preview of the final result")


if __name__ == '__main__':
    main()