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
from skimage import color, feature, measure
import argparse
from pathlib import Path
import svgwrite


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
                    preserve_details=True, n_detail_colors=4, n_brown_colors=3):
    """
    Reduce image to n_colors using k-means clustering.

    If use_superpixels=True, uses SLIC superpixel segmentation first to create
    edge-respecting regions, then applies k-means to superpixel colors.
    This preserves sharp edges while simplifying uniform regions.

    If preserve_details=True, limits background browns to n_brown_colors and
    uses remaining colors for details (eyes, accessories, etc.).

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
            # Separate browns from other colors
            print(f"Clustering browns separately (max {n_brown_colors} brown shades)...")

            # Convert to HSV to identify browns
            superpixel_colors_hsv = color.rgb2hsv(superpixel_colors.reshape(1, -1, 3) / 255.0).reshape(-1, 3)

            # Brown/tan/orange hue range: roughly 0-60 degrees (0-0.167 in 0-1 scale)
            # Also needs to have moderate saturation (not gray, not super saturated)
            hue = superpixel_colors_hsv[:, 0]
            saturation = superpixel_colors_hsv[:, 1]
            value = superpixel_colors_hsv[:, 2]

            # Identify browns: orange/yellow/tan hue, moderate saturation
            # Include both light-medium browns AND very dark browns (for nose, dark fur)
            is_light_brown = ((hue >= 0.02) & (hue <= 0.15) &  # Orange/brown hue range
                             (saturation >= 0.15) & (saturation <= 0.8) &  # Not gray, not super saturated
                             (value >= 0.3))  # Not too dark

            # Also include very dark colors (nose, eyes, dark fur) - these are often browns too
            is_dark = (value <= 0.35)  # Very dark regardless of hue

            is_brown = is_light_brown | is_dark

            brown_superpixels = superpixel_colors[is_brown]
            non_brown_superpixels = superpixel_colors[~is_brown]

            print(f"Found {len(brown_superpixels)} brown superpixels, {len(non_brown_superpixels)} non-brown superpixels")

            all_colors = []

            # Cluster browns with limited colors
            if len(brown_superpixels) > 0:
                n_brown = min(n_brown_colors, len(brown_superpixels))
                if n_brown > 0:
                    brown_kmeans = KMeans(n_clusters=n_brown, random_state=42, n_init=10)
                    brown_kmeans.fit(brown_superpixels)
                    brown_colors = brown_kmeans.cluster_centers_
                    all_colors.append(brown_colors)
                    print(f"Allocated {n_brown} colors for browns")

            # Use remaining colors for non-browns (details, highlights, etc.)
            n_other_colors = n_colors - len(all_colors[0]) if len(all_colors) > 0 else n_colors
            if len(non_brown_superpixels) > 0 and n_other_colors > 0:
                n_other = min(n_other_colors, len(non_brown_superpixels))
                other_kmeans = KMeans(n_clusters=n_other, random_state=42, n_init=10)
                other_kmeans.fit(non_brown_superpixels)
                other_colors = other_kmeans.cluster_centers_
                all_colors.append(other_colors)
                print(f"Allocated {n_other} colors for details/non-browns")

            # Combine palettes
            if len(all_colors) > 0:
                colors = np.vstack(all_colors)
            else:
                # Fallback
                kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
                kmeans.fit(superpixel_colors)
                colors = kmeans.cluster_centers_

            # Assign each superpixel to nearest color
            from scipy.spatial.distance import cdist
            distances = cdist(superpixel_colors, colors)
            superpixel_labels = np.argmin(distances, axis=1)

        else:
            # Original approach without detail preservation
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


def merge_small_regions(label_array, min_size=100):
    """
    Merge small regions with their largest neighboring region.
    This actually removes small fragments instead of just hiding them.
    """
    print(f"Merging regions smaller than {min_size} pixels...")

    # Find all unique labels
    unique_labels = np.unique(label_array)
    merged_array = label_array.copy()
    merged_count = 0

    for label in unique_labels:
        # Create binary mask for this color
        mask = (label_array == label)

        # Find connected components
        labeled_mask, num_features = ndimage.label(mask)

        # Check each component
        for region_id in range(1, num_features + 1):
            region_mask = (labeled_mask == region_id)
            region_size = np.sum(region_mask)

            if region_size < min_size:
                # Find neighbors by dilating and checking adjacent labels
                dilated = ndimage.binary_dilation(region_mask, iterations=1)
                border = dilated & ~region_mask

                # Get neighboring labels
                neighbor_labels = merged_array[border]
                neighbor_labels = neighbor_labels[neighbor_labels != label]

                if len(neighbor_labels) > 0:
                    # Find most common neighboring label
                    unique, counts = np.unique(neighbor_labels, return_counts=True)
                    most_common_neighbor = unique[np.argmax(counts)]

                    # Merge with most common neighbor
                    merged_array[region_mask] = most_common_neighbor
                    merged_count += 1

    print(f"Merged {merged_count} small regions")
    return merged_array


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


def find_region_centers(region_mask, min_distance=30):
    """
    Find the best position(s) for placing numbers in the region.
    For dumbbell-shaped or elongated regions, returns multiple positions.
    Uses distance transform to find local maxima (bulges/blobs).

    Args:
        region_mask: Boolean mask of the region
        min_distance: Minimum distance between number placements (pixels)

    Returns:
        List of (x, y) tuples for number placement
    """
    if not np.any(region_mask):
        return []

    # Use distance transform to find points furthest from edges
    distance = ndimage.distance_transform_edt(region_mask)

    # Find local maxima in the distance transform
    # These represent distinct "bulges" or wide areas in the region
    from scipy import ndimage as ndi

    # Use a maximum filter to find local peaks
    local_max = (distance == ndi.maximum_filter(distance, size=min_distance))

    # Only consider peaks that are actually in the region
    local_max = local_max & region_mask

    # Get coordinates of all local maxima
    peak_coords = np.argwhere(local_max)

    if len(peak_coords) == 0:
        # Fallback to global maximum
        max_dist_idx = np.unravel_index(np.argmax(distance), distance.shape)
        return [(int(max_dist_idx[1]), int(max_dist_idx[0]))]

    # Sort peaks by their distance value (largest first)
    peak_distances = [distance[y, x] for y, x in peak_coords]
    sorted_indices = np.argsort(peak_distances)[::-1]

    # Return centers, with largest clearance areas first
    centers = [(int(peak_coords[i][1]), int(peak_coords[i][0]))
               for i in sorted_indices]

    return centers


def find_fitting_font_size(region_mask, center, text, initial_font_size, min_font_size):
    """
    Find the largest font size that fits the text within the region bounds.

    Args:
        region_mask: Boolean mask of the region
        center: (x, y) center position for the text
        text: The text string to fit
        initial_font_size: Starting font size
        min_font_size: Minimum acceptable font size

    Returns:
        Font size that fits, or min_font_size if nothing fits perfectly
    """
    # Approximate character dimensions (width and height as fraction of font size)
    # These are conservative estimates for bold Arial
    char_width_ratio = 0.7  # Bold characters are wider
    char_height_ratio = 1.2  # Include some vertical padding

    for font_size in range(initial_font_size, min_font_size - 1, -1):
        # Estimate text bounding box
        text_width = len(text) * font_size * char_width_ratio
        text_height = font_size * char_height_ratio

        # Calculate bounding box corners (centered on center point)
        half_width = text_width / 2
        half_height = text_height / 2

        x_min = int(center[0] - half_width)
        x_max = int(center[0] + half_width)
        y_min = int(center[1] - half_height)
        y_max = int(center[1] + half_height)

        # Check if bounding box is within image bounds
        if x_min < 0 or y_min < 0 or y_max >= region_mask.shape[0] or x_max >= region_mask.shape[1]:
            continue

        # Check if all corners and edges of the text box are within the region
        # Sample points around the text bounding box perimeter
        points_to_check = [
            (x_min, y_min), (x_max, y_min), (x_min, y_max), (x_max, y_max),  # Corners
            (center[0], y_min), (center[0], y_max),  # Top and bottom centers
            (x_min, center[1]), (x_max, center[1])   # Left and right centers
        ]

        all_in_region = True
        for x, y in points_to_check:
            if 0 <= y < region_mask.shape[0] and 0 <= x < region_mask.shape[1]:
                if not region_mask[y, x]:
                    all_in_region = False
                    break
            else:
                all_in_region = False
                break

        if all_in_region:
            return font_size

    # If no size fits perfectly, use minimum font size anyway
    return min_font_size


def create_svg_outline(img_shape, regions, colors, min_region_size=100,
                       min_font_size=10, max_font_size=24, font_scale_factor=5):
    """
    Create SVG outline/numbered canvas with adaptive font sizing.

    Args:
        img_shape: Tuple of (height, width)
        regions: List of (color_label, region_mask) tuples
        colors: Array of RGB color values
        min_region_size: Minimum region size to draw/number
        min_font_size: Minimum readable font size (default 10px, regions that need smaller get no number)
        max_font_size: Maximum font size cap
        font_scale_factor: Controls font scaling (higher = smaller fonts)

    Returns:
        dwg: SVG drawing object
        label_to_number: Dict mapping color labels to numbers
    """
    print("Creating SVG outline with adaptive numbering...")
    height, width = img_shape[:2]

    # Create SVG drawing
    dwg = svgwrite.Drawing(size=(width, height))

    # Track region numbering
    region_count = 0
    label_to_number = {}

    # First pass: collect boundaries and prepare numbering
    boundary_regions = []
    number_placements = []

    for color_label, region_mask in regions:
        region_size = np.sum(region_mask)

        # Always draw boundaries for ALL regions
        boundary_regions.append(region_mask)

        # Assign a number to this color if we haven't yet
        if color_label not in label_to_number:
            region_count += 1
            label_to_number[color_label] = region_count

        number = label_to_number[color_label]

        # Calculate adaptive font size
        font_size = max(min_font_size,
                       min(max_font_size,
                           int(np.sqrt(region_size) / font_scale_factor)))

        # Find all good positions for numbers in this region (handles dumbbell shapes)
        centers = find_region_centers(region_mask, min_distance=50)

        # Track placements for this region to avoid overlaps
        region_placements = []

        # For each potential center, check if number fits and not too close to existing placements
        for center in centers:
            # Check if this center is far enough from existing placements in this region
            too_close = False
            for existing in region_placements:
                distance = np.sqrt((center[0] - existing[0])**2 + (center[1] - existing[1])**2)
                if distance < 60:  # Minimum 60 pixels between numbers in same region
                    too_close = True
                    break

            if too_close:
                continue

            fitting_font_size = find_fitting_font_size(
                region_mask, center, str(number), font_size, min_font_size
            )

            # Add this placement
            number_placements.append({
                'number': number,
                'font_size': fitting_font_size,
                'center': center
            })
            region_placements.append(center)

    # Draw all region boundaries as paths
    for region_mask in boundary_regions:

        # Find contours of this region
        # Pad the mask to ensure contours close properly at edges
        padded_mask = np.pad(region_mask, pad_width=1, mode='constant', constant_values=0)
        contours = measure.find_contours(padded_mask, 0.5)

        # Draw each contour as an SVG path
        for contour in contours:
            if len(contour) < 3:  # Skip degenerate contours
                continue

            # Adjust coordinates back from padded mask
            contour = contour - 1

            # Convert contour to SVG path
            path_data = []
            for i, (y, x) in enumerate(contour):
                if i == 0:
                    path_data.append(f'M {x:.2f},{y:.2f}')
                else:
                    path_data.append(f'L {x:.2f},{y:.2f}')
            path_data.append('Z')  # Close path

            # Add path to SVG
            dwg.add(dwg.path(d=' '.join(path_data),
                           stroke='black',
                           fill='none',
                           stroke_width=1.5))

    # Draw numbers (after boundaries so they appear on top)
    for placement in number_placements:
        center = placement['center']
        font_size = placement['font_size']
        number = placement['number']

        # Add text element with transparent background
        text = dwg.text(str(number),
                      insert=(center[0], center[1]),
                      text_anchor='middle',
                      dominant_baseline='middle',
                      font_size=f'{font_size}px',
                      font_family='Arial, sans-serif',
                      font_weight='bold',
                      fill='black')
        dwg.add(text)

    print(f"Created SVG with {len(boundary_regions)} regions, {len(number_placements)} number placements, and {region_count} unique colors")
    return dwg, label_to_number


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
    parser.add_argument('--detail-colors', type=int, default=25,
                       help='Number of colors to preserve for details like eyes, accessories (default: 12)')
    parser.add_argument('--brown-colors', type=int, default=4,
                       help='Maximum number of brown/tan shades for fur (default: 4)')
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
        not args.no_detail_preservation, args.detail_colors, args.brown_colors
    )
    quantized_img.save(output_dir / 'quantized.png')
    print(f"Saved quantized image")

    # Find ALL regions (before merging) so we can draw all boundaries
    all_regions = find_regions(label_array)

    # Create SVG outline with all regions
    # The create_svg_outline function will handle numbering only larger regions
    svg_dwg, label_to_number = create_svg_outline(
        (img.height, img.width), all_regions, colors, args.min_region_size
    )
    svg_dwg.saveas(str(output_dir / 'canvas_outline.svg'))
    print(f"Saved SVG canvas outline")
    
    # Create color reference
    reference = create_color_reference(colors, label_to_number)
    reference.save(output_dir / 'color_reference.png')
    print(f"Saved color reference")
    
    print(f"\nDone! Check the '{output_dir}' directory for:")
    print("  - canvas_outline.svg: The vector template to paint")
    print("  - color_reference.png: Color guide with numbers")
    print("  - quantized.png: Preview of the final result")


if __name__ == '__main__':
    main()