"""
Convert All_Batteries_Comparison.svg files from Selected_HIs to 16:9 aspect ratio.
Content is NOT stretched or distorted — vertical padding is added above/below.
Original files are left untouched; output goes to Selected_HIs_16x9/.
"""
import os
import re
import xml.etree.ElementTree as ET

SVG_NS = 'http://www.w3.org/2000/svg'
XLINK_NS = 'http://www.w3.org/1999/xlink'

ET.register_namespace('', SVG_NS)
ET.register_namespace('xlink', XLINK_NS)


def tag(name: str) -> str:
    return f'{{{SVG_NS}}}{name}'


def process_svg(svg_path: str, out_path: str) -> None:
    # Read original text to preserve DOCTYPE which ElementTree discards
    with open(svg_path, 'r', encoding='utf-8') as f:
        original_text = f.read()

    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Parse current dimensions
    width = float(root.get('width').replace('pt', ''))
    height = float(root.get('height').replace('pt', ''))
    new_height = width * 9.0 / 16.0
    offset_y = (new_height - height) / 2.0

    # Add a full-canvas white background rect as the first child
    bg_rect = ET.Element(tag('rect'))
    bg_rect.set('id', 'bg_16x9')
    bg_rect.set('x', '0')
    bg_rect.set('y', '0')
    bg_rect.set('width', str(width))
    bg_rect.set('height', str(new_height))
    bg_rect.set('fill', '#ffffff')
    root.insert(0, bg_rect)

    # Find figure_1 and wrap its contents to shift them down
    figure_1 = root.find(f'.//{tag("g")}[@id="figure_1"]')
    if figure_1 is None:
        raise ValueError(f"Could not find figure_1 group in {svg_path}")

    # Apply the vertical centering transform
    existing_transform = figure_1.get('transform', '')
    new_transform = f'translate(0, {offset_y})'
    if existing_transform:
        new_transform = f'{existing_transform} {new_transform}'
    figure_1.set('transform', new_transform)

    # Update SVG root attributes
    root.set('width', f'{width}pt')
    root.set('height', f'{new_height}pt')
    root.set('viewBox', f'0 0 {width} {new_height}')

    # Serialize to string
    xml_bytes = ET.tostring(root, encoding='utf-8', xml_declaration=True)

    # Reconstruct: use the DOCTYPE from the original
    doctype_match = re.search(r'<!DOCTYPE[^>]*>', original_text)
    doctype_str = doctype_match.group(0) if doctype_match else ''

    # Write output
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(xml_bytes)

    # Now fix the file to include DOCTYPE after XML declaration
    with open(out_path, 'r', encoding='utf-8') as f:
        content = f.read()

    if doctype_str:
        # Insert DOCTYPE right after the XML declaration (handle both quote styles)
        content = re.sub(
            r'<\?xml[^?]*\?>',
            lambda m: m.group(0) + '\n' + doctype_str,
            content,
            count=1
        )

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(content)

    return width, height, new_height, offset_y


def main():
    base_dir = r'E:\论文工作\Selected_HIs'
    output_dir = r'E:\论文工作\Selected_HIs_16x9'

    print("Input:  " + base_dir)
    print("Output: " + output_dir)
    print("-" * 60)

    for folder in sorted(os.listdir(base_dir)):
        folder_path = os.path.join(base_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        for fname in sorted(os.listdir(folder_path)):
            if not fname.endswith('_All_Batteries_Comparison.svg'):
                continue

            svg_path = os.path.join(folder_path, fname)
            out_path = os.path.join(output_dir, folder, fname)

            w, h, nh, off = process_svg(svg_path, out_path)
            print(f"[OK] {folder}/{fname}")
            print(f"  {w:.1f} x {h:.1f} -> {w:.1f} x {nh:.1f}  (offset: +{off:.1f}pt, ratio: {w/nh:.4f} = 16:9)")

    print("-" * 60)
    print("Done! All files saved to: " + output_dir)


if __name__ == '__main__':
    main()
