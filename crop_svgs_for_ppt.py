"""
Prepare Matplotlib All_Batteries_Comparison SVGs for PPT.

Strategy: Remove the full-canvas white background (patch_1)
using regex. Do NOT change viewBox — this guarantees zero
content clipping. The resulting SVG has a transparent/natural
background that integrates cleanly into PPT slides.
"""

import re
from pathlib import Path

SRC_DIR = Path('E:/论文工作/Selected_HIs')
DST_DIR = Path('E:/论文工作/Selected_HIs_Cropped')


def remove_white_background(svg_text):
    """Remove the full-canvas white fill rectangle.

    Matplotlib renders a <g id='patch_1'> containing a <path>
    that fills the entire canvas with #ffffff. We remove that
    <g> element entirely so the figure has no background fill.

    The <g id='patch_1'> block is always the first visible
    element inside <g id='figure_1'> and contains exactly one
    inner </g> (its own closing tag), so a non-greedy match
    from its opening to its closing tag works reliably.
    """
    pattern = re.compile(r'<g\s+id="patch_1">.*?</g>', re.DOTALL)
    result = pattern.sub('', svg_text, count=1)
    if result == svg_text:
        print('    (WARNING: patch_1 not found — already removed or format changed)')
    else:
        print('    (patch_1 removed)')
    return result


def crop_one_svg(src_path, dst_path):
    svg_text = src_path.read_text(encoding='utf-8')

    # Remove full-canvas white background
    svg_text = remove_white_background(svg_text)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(svg_text, encoding='utf-8')


def main():
    print('=' * 60)
    print('  Preparing 6 SVGs for PPT — remove white bg only')
    print('=' * 60)

    count = 0
    for svg_path in sorted(SRC_DIR.rglob('*All_Batteries_Comparison.svg')):
        rel = svg_path.relative_to(SRC_DIR)
        out_path = DST_DIR / rel

        print(f'  {rel}')
        crop_one_svg(svg_path, out_path)

        orig_sz = svg_path.stat().st_size
        new_sz = out_path.stat().st_size
        print(f'    {orig_sz:,} -> {new_sz:,} bytes')
        count += 1

    print(f'\n  Done: {count} SVGs -> {DST_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()
