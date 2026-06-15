"""
Comprehensive PPTX modification script.
Operates on unpacked PPTX XML files to preserve exact formatting.
"""
import os
import shutil
import re
from defusedxml import minidom
from xml.dom import minidom as std_minidom

UNPACKED = r"E:\论文工作\unpacked"
MEDIA = os.path.join(UNPACKED, "ppt", "media")
SLIDES = os.path.join(UNPACKED, "ppt", "slides")
RELS = os.path.join(SLIDES, "_rels")

NS = {
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
}

def parse_xml(path):
    return minidom.parse(path)

def write_xml(doc, path):
    with open(path, 'w', encoding='utf-8') as f:
        # Write XML declaration + doctored output
        xml_str = doc.toxml(encoding='utf-8').decode('utf-8')
        # Fix self-closing tags that defusedxml might have changed
        f.write(xml_str)

def add_image_to_slide(slide_xml_path, rels_path, img_filename, x, y, cx, cy, descr="", rid=None):
    """Add an image element to a slide XML and update rels."""
    # 1. Add relationship
    rels_doc = parse_xml(rels_path)
    rels_root = rels_doc.documentElement

    # Find next relationship ID
    existing_rids = []
    for rel in rels_root.getElementsByTagNameNS('*', 'Relationship'):
        rid = rel.getAttribute('Id')
        existing_rids.append(rid)

    next_num = 1
    while f'rId{next_num}' in existing_rids:
        next_num += 1
    new_rid = rid if rid else f'rId{next_num}'

    rel = rels_doc.createElement('Relationship')
    rel.setAttribute('Id', new_rid)
    rel.setAttribute('Type', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image')
    rel.setAttribute('Target', f'../media/{img_filename}')
    rels_root.appendChild(rel)

    # Write rels back
    xml_str = rels_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(rels_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

    # 2. Add picture element to slide
    slide_doc = parse_xml(slide_xml_path)
    spTree = slide_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

    # Find highest existing shape ID
    all_elements = spTree.getElementsByTagNameNS('*', 'cNvPr')
    max_id = 0
    for el in all_elements:
        try:
            id_val = int(el.getAttribute('id'))
            if id_val > max_id:
                max_id = id_val
        except:
            pass
    new_id = max_id + 1

    # Create pic element
    pic = slide_doc.createElementNS(NS['p'], 'p:pic')

    nvPicPr = slide_doc.createElementNS(NS['p'], 'p:nvPicPr')
    cNvPr = slide_doc.createElementNS(NS['p'], 'p:cNvPr')
    cNvPr.setAttribute('id', str(new_id))
    cNvPr.setAttribute('name', f'Picture {new_id}')
    if descr:
        cNvPr.setAttribute('descr', descr)
    nvPicPr.appendChild(cNvPr)

    cNvPicPr = slide_doc.createElementNS(NS['p'], 'p:cNvPicPr')
    picLocks = slide_doc.createElementNS(NS['a'], 'a:picLocks')
    picLocks.setAttribute('noChangeAspect', '1')
    cNvPicPr.appendChild(picLocks)
    nvPicPr.appendChild(cNvPicPr)

    nvPr = slide_doc.createElementNS(NS['p'], 'p:nvPr')
    nvPicPr.appendChild(nvPr)
    pic.appendChild(nvPicPr)

    # blipFill
    blipFill = slide_doc.createElementNS(NS['p'], 'p:blipFill')
    blip = slide_doc.createElementNS(NS['a'], 'a:blip')
    blip.setAttributeNS(NS['r'], 'r:embed', new_rid)
    blipFill.appendChild(blip)

    stretch = slide_doc.createElementNS(NS['a'], 'a:stretch')
    fillRect = slide_doc.createElementNS(NS['a'], 'a:fillRect')
    stretch.appendChild(fillRect)
    blipFill.appendChild(stretch)
    pic.appendChild(blipFill)

    # spPr
    spPr = slide_doc.createElementNS(NS['p'], 'p:spPr')
    xfrm = slide_doc.createElementNS(NS['a'], 'a:xfrm')
    off = slide_doc.createElementNS(NS['a'], 'a:off')
    off.setAttribute('x', str(x))
    off.setAttribute('y', str(y))
    ext = slide_doc.createElementNS(NS['a'], 'a:ext')
    ext.setAttribute('cx', str(cx))
    ext.setAttribute('cy', str(cy))
    xfrm.appendChild(off)
    xfrm.appendChild(ext)
    spPr.appendChild(xfrm)

    prstGeom = slide_doc.createElementNS(NS['a'], 'a:prstGeom')
    prstGeom.setAttribute('prst', 'rect')
    avLst = slide_doc.createElementNS(NS['a'], 'a:avLst')
    prstGeom.appendChild(avLst)
    spPr.appendChild(prstGeom)

    pic.appendChild(spPr)
    spTree.appendChild(pic)

    # Write slide back
    xml_str = slide_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(slide_xml_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

    return new_rid

def edit_text_in_shape(slide_xml_path, shape_name, new_text_paragraphs):
    """Replace all text in a named shape with new paragraphs."""
    slide_doc = parse_xml(slide_xml_path)
    spTree = slide_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

    for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
        nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
        if nvSpPr:
            cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
            if cNvPr and cNvPr[0].getAttribute('name') == shape_name:
                txBody = sp.getElementsByTagNameNS(NS['p'], 'txBody')[0]
                # Remove existing paragraphs
                for p in list(txBody.getElementsByTagNameNS(NS['a'], 'p')):
                    txBody.removeChild(p)
                # Get lstStyle (keep it)
                lstStyle = txBody.getElementsByTagNameNS(NS['a'], 'lstStyle')
                # Add new paragraphs
                for para_text in new_text_paragraphs:
                    a_p = slide_doc.createElementNS(NS['a'], 'a:p')
                    a_pPr = slide_doc.createElementNS(NS['a'], 'a:pPr')
                    a_pPr.setAttribute('algn', 'l')
                    a_p.appendChild(a_pPr)
                    a_r = slide_doc.createElementNS(NS['a'], 'a:r')
                    a_rPr = slide_doc.createElementNS(NS['a'], 'a:rPr')
                    a_rPr.setAttribute('lang', 'zh-CN')
                    a_rPr.setAttribute('sz', '1300')
                    a_rPr.setAttribute('b', '0')
                    a_r.appendChild(a_rPr)
                    a_t = slide_doc.createElementNS(NS['a'], 'a:t')
                    a_t.appendChild(slide_doc.createTextNode(para_text))
                    a_r.appendChild(a_t)
                    a_p.appendChild(a_r)
                    # Insert before lstStyle if it exists
                    if lstStyle:
                        txBody.insertBefore(a_p, lstStyle[0])
                    else:
                        txBody.appendChild(a_p)

                xml_str = slide_doc.toxml(encoding='utf-8').decode('utf-8')
                with open(slide_xml_path, 'w', encoding='utf-8') as f:
                    f.write(xml_str)
                return True
    return False

def replace_image_in_slide(slide_xml_path, rels_path, pic_cnvpr_name, new_img_filename, new_descr=""):
    """Replace an existing image reference in a slide."""
    slide_doc = parse_xml(slide_xml_path)
    spTree = slide_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

    for pic in spTree.getElementsByTagNameNS(NS['p'], 'pic'):
        nvPicPr = pic.getElementsByTagNameNS(NS['p'], 'nvPicPr')
        if nvPicPr:
            cNvPr = nvPicPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
            if cNvPr and cNvPr[0].getAttribute('name') == pic_cnvpr_name:
                # Update descr
                if new_descr:
                    cNvPr[0].setAttribute('descr', new_descr)
                # Update blip reference
                blip = pic.getElementsByTagNameNS(NS['a'], 'blip')[0]
                old_rid = blip.getAttributeNS(NS['r'], 'embed')

                # Update rels file to point to new image
                rels_doc = parse_xml(rels_path)
                for rel in rels_doc.getElementsByTagNameNS('*', 'Relationship'):
                    if rel.getAttribute('Id') == old_rid:
                        rel.setAttribute('Target', f'../media/{new_img_filename}')
                        break

                xml_str = rels_doc.toxml(encoding='utf-8').decode('utf-8')
                with open(rels_path, 'w', encoding='utf-8') as f:
                    f.write(xml_str)

                xml_str = slide_doc.toxml(encoding='utf-8').decode('utf-8')
                with open(slide_xml_path, 'w', encoding='utf-8') as f:
                    f.write(xml_str)
                return True
    return False

def create_new_slide_from_template(template_slide_num, new_slide_num):
    """Duplicate a slide XML file to create a new slide."""
    src = os.path.join(SLIDES, f'slide{template_slide_num}.xml')
    dst = os.path.join(SLIDES, f'slide{new_slide_num}.xml')
    shutil.copy2(src, dst)

    # Copy rels
    src_rels = os.path.join(RELS, f'slide{template_slide_num}.xml.rels')
    dst_rels = os.path.join(RELS, f'slide{new_slide_num}.xml.rels')
    shutil.copy2(src_rels, dst_rels)
    print(f"Created slide{new_slide_num}.xml from slide{template_slide_num}.xml")

def update_presentation_xml(new_total_slides):
    """Update presentation.xml to include new slides."""
    pres_path = os.path.join(UNPACKED, "ppt", "presentation.xml")
    pres_rels_path = os.path.join(UNPACKED, "ppt", "_rels", "presentation.xml.rels")
    content_types_path = os.path.join(UNPACKED, "[Content_Types].xml")

    # Update presentation.xml - sldIdLst
    pres_doc = parse_xml(pres_path)
    sldIdLst = pres_doc.getElementsByTagNameNS(NS['p'], 'sldIdLst')[0]

    # Remove existing sldId elements
    for sld in list(sldIdLst.getElementsByTagNameNS(NS['p'], 'sldId')):
        sldIdLst.removeChild(sld)

    # Rebuild with all slides
    for i in range(1, new_total_slides + 1):
        sldId = pres_doc.createElementNS(NS['p'], 'p:sldId')
        sldId.setAttribute('id', str(255 + i))
        sldId.setAttributeNS(NS['r'], 'r:id', f'rId{6 + i}')
        sldIdLst.appendChild(sldId)

    xml_str = pres_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(pres_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

    # Update presentation.xml.rels
    rels_doc = parse_xml(pres_rels_path)
    rels_root = rels_doc.documentElement

    # Remove old slide relationships
    for rel in list(rels_root.getElementsByTagNameNS('*', 'Relationship')):
        if rel.getAttribute('Type') == 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide':
            rels_root.removeChild(rel)

    # Add slide relationships
    for i in range(1, new_total_slides + 1):
        rel = rels_doc.createElement('Relationship')
        rel.setAttribute('Id', f'rId{6 + i}')
        rel.setAttribute('Type', 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide')
        rel.setAttribute('Target', f'slides/slide{i}.xml')
        rels_root.appendChild(rel)

    xml_str = rels_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(pres_rels_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

    # Update Content_Types.xml
    ct_doc = parse_xml(content_types_path)
    types_root = ct_doc.documentElement

    # Remove old slide overrides
    for ovr in list(types_root.getElementsByTagNameNS('*', 'Override')):
        part = ovr.getAttribute('PartName')
        if '/ppt/slides/slide' in part:
            types_root.removeChild(ovr)

    # Add slide overrides
    for i in range(1, new_total_slides + 1):
        ovr = ct_doc.createElement('Override')
        ovr.setAttribute('PartName', f'/ppt/slides/slide{i}.xml')
        ovr.setAttribute('ContentType', 'application/vnd.openxmlformats-officedocument.presentationml.slide+xml')
        types_root.appendChild(ovr)

    xml_str = ct_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(content_types_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

    print(f"Updated presentation.xml, rels, and Content_Types.xml for {new_total_slides} slides")


# ============================================================
# STEP 1: Modify Slide 5 - Add aging mechanism image
# ============================================================
print("=" * 60)
print("STEP 1: Modifying Slide 5 - Adding aging mechanism figure")
print("=" * 60)

# Add image to slide 5 left panel (below aging mechanism text)
# Slide 5 left panel goes from x=731520, y=1371600 to x=6035040, y=6492240
# Text area is at y=1920240, height=4114800
# We need to: 1) Shrink text area 2) Add image below text
# Let's put the image at bottom half of left panel

# First, read slide5.xml and modify TextBox 6 to be shorter
slide5_path = os.path.join(SLIDES, "slide5.xml")
slide5_rels = os.path.join(RELS, "slide5.xml.rels")

slide5_doc = parse_xml(slide5_path)
spTree = slide5_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

# Find TextBox 6 and reduce its height, then add image below it
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            # Reduce text box height to make room for image
            # Original: y=1920240, cy=4114800
            # Change to: y=1920240, cy=2194560 (about half)
            for xfrm in sp.getElementsByTagNameNS(NS['a'], 'xfrm'):
                ext = xfrm.getElementsByTagNameNS(NS['a'], 'ext')[0]
                ext.setAttribute('cy', '2194560')  # Reduced height
            break

xml_str = slide5_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide5_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

# Now add image below the text
# Image position: left side, below the text box
# Text ends at y=1920240+2194560=4114800
# Image: x=914400, y=4297680, cx=4846320, cy=1828800
# Actually, let me make the image fill the bottom portion of the left panel
add_image_to_slide(
    slide5_path, slide5_rels,
    "image_aging_mech.png",
    x=914400, y=4297680,
    cx=4846320, cy=1920240,
    descr="Fig_Aging_Mechanism.svg"
)
print("Added aging mechanism image to Slide 5")


# ============================================================
# STEP 2: Create new slides after Slide 5 for NASA PCoE images
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Creating new slides for NASA PCoE data visualization")
print("=" * 60)

# We need to create 2 new slides (slide5b and slide5c) based on the slide7 layout
# First, rename existing slides to make room
# Current: slides 1-16
# New: slides 1-5, 5b, 5c, 6-16 = 18 slides total
# Strategy: We'll create slides 17 and 18, then reorder in presentation.xml

create_new_slide_from_template(7, 17)  # Template from slide7
create_new_slide_from_template(7, 18)  # Template from slide7

# Update presentation for 18 slides
update_presentation_xml(18)

# Now edit slide 17 (first new slide): 图片1 + 图片2
print("Editing slide 17 (NASA PCoE: Setup Photos)...")
slide17_path = os.path.join(SLIDES, "slide17.xml")
slide17_rels = os.path.join(RELS, "slide17.xml.rels")

# Update title
slide17_doc = parse_xml(slide17_path)
spTree = slide17_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('03  NASA PCoE数据集 —— 实验装置与电池样品')
            break

# Update left panel text (TextBox 6 and TextBox 7)
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI2' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('NASA PCoE电池测试实验装置')
                        elif '恒流' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('实验采用18650锂离子电池，在24°C恒温环境下进行充放电循环测试。')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 7':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('图1：NASA PCoE电池测试平台与18650电池实物照片，展示实验硬件配置与被测电池样本。')
            break

# Update right panel text (TextBox 11 and TextBox 12)
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 11':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI3' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('电池测试数据采集系统')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 12':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('图2：数据采集系统界面，展示充放电循环过程中电压、电流、温度等参数的实时监测与记录。')
            break

# Update page number
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 16':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('P5b')

xml_str = slide17_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide17_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

# Replace images on slide17
replace_image_in_slide(slide17_path, slide17_rels, "Picture 8", "image_setup1.png", "图片1.png")
replace_image_in_slide(slide17_path, slide17_rels, "Picture 13", "image_setup2.png", "图片2.png")
print("Slide 17 (P5b) configured: Setup photos")

# Now edit slide 18 (second new slide): Voltage curves
print("Editing slide 18 (NASA PCoE: Voltage Curves)...")
slide18_path = os.path.join(SLIDES, "slide18.xml")
slide18_rels = os.path.join(RELS, "slide18.xml.rels")

slide18_doc = parse_xml(slide18_path)
spTree = slide18_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

# Update title
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('03  NASA PCoE数据集 —— 充放电电压曲线分析')
            break

# Update left panel
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI2' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('四块电池全寿命周期充放电电压曲线')
                        elif '恒流' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('展示了B0005/B0006/B0007/B0018四块电池从初始循环到失效循环的充放电电压曲线演变过程。')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 7':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('图3：四块电池全寿命充放电电压曲线组合图。随循环次数增加，充电电压曲线左移（充电时间缩短），放电电压曲线左移（放电时间缩短），反映电池容量持续衰减。')
            break

# Update right panel
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 11':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI3' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('首次循环与最后循环对比')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 12':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('图4：首次循环与最后循环的充放电电压曲线直接对比。可清晰观察到老化导致的电压曲线显著变化：充电曲线变陡、放电平台缩短，容量衰减直观可见。')
            break

# Update page number
for sp in spTree.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 16':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('P5c')

xml_str = slide18_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide18_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

replace_image_in_slide(slide18_path, slide18_rels, "Picture 8", "image_voltage_curves.png", "Fig_Voltage_Curves_Combined.svg")
replace_image_in_slide(slide18_path, slide18_rels, "Picture 13", "image_first_last.png", "Fig_First_vs_Last_Comparison.svg")
print("Slide 18 (P5c) configured: Voltage curves")

print("\nDone with new slides!")


# ============================================================
# STEP 3: Replace HI images on Slides 7, 8, 9
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Replacing HI images on Slides 7, 8, 9")
print("=" * 60)

# --- Slide 7 (now index 7): HI01 (charge) + HI06 (discharge) ---
# Note: After adding 2 slides, original slide7 is still at position 7 in the XML
# But wait - we added slides 17 and 18. The slide numbering in XML files stays the same
# (slide7.xml is still slide7.xml). The order is determined by presentation.xml.
# We need to reorder in presentation.xml later.

slide7_path = os.path.join(SLIDES, "slide7.xml")
slide7_rels = os.path.join(RELS, "slide7.xml.rels")

slide7_doc = parse_xml(slide7_path)
spTree7 = slide7_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

# Update title
for sp in spTree7.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('04  健康因子 —— 充电与放电特征 (HI01 & HI06)')
            break

# Update left panel (HI01 - 等压升充电时间)
for sp in spTree7.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI2' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI01  等压升充电时间 (3.8V→4.1V Charging Time)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 7':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：充电过程中电压从3.8V升至4.1V所需的时间。随电池老化，内阻增大，恒流充电阶段缩短，等压升时间持续减少。与SOH呈强正相关，精确反映充电阶段退化。')
            break

# Update right panel (HI06 - 放电电压曲线面积)
for sp in spTree7.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 11':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI3' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI06  放电电压曲线面积 (Discharge Voltage Curve Area)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 12':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：放电电压曲线与时间轴围成的面积，综合反映放电能量输出能力。老化导致放电电压平台下降、放电时间缩短，面积持续减小。与SOH呈强正相关，对容量衰减敏感。')
            break

xml_str = slide7_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide7_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

replace_image_in_slide(slide7_path, slide7_rels, "Picture 8", "image_hi01.png", "HI01_All_Batteries_Comparison.svg")
replace_image_in_slide(slide7_path, slide7_rels, "Picture 13", "image_hi06.png", "HI06_All_Batteries_Comparison.svg")
print("Slide 7 updated: HI01 + HI06")


# --- Slide 8: HI10 (impedance) + HI14 (capacity) ---
slide8_path = os.path.join(SLIDES, "slide8.xml")
slide8_rels = os.path.join(RELS, "slide8.xml.rels")

slide8_doc = parse_xml(slide8_path)
spTree8 = slide8_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

for sp in spTree8.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('04  健康因子 —— 阻抗与容量特征 (HI10 & HI14)')
            break

# Left panel: HI10 (欧姆内阻)
for sp in spTree8.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI4' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI10  欧姆内阻(优化) (Optimized Ohmic Resistance)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 7':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：通过优化算法从充放电数据中提取的电池欧姆内阻估计值。SEI膜增厚和电解液分解导致内阻持续增加。与SOH呈强负相关(r≈-0.91)，是表征电池老化程度的核心参数。')
            break

# Right panel: HI14 (容量增量峰值)
for sp in spTree8.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 11':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI6' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI14  容量增量峰值 (Incremental Capacity Peak)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 12':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：容量增量分析(ICA)曲线的峰值高度 dQ/dV|max。反映电极活性材料的相变行为强度。老化导致活性材料损失(LAM)，ICA峰值持续降低。与SOH呈强正相关，具有明确的电化学物理意义。')
            break

xml_str = slide8_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide8_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

replace_image_in_slide(slide8_path, slide8_rels, "Picture 8", "image_hi10.png", "HI10_All_Batteries_Comparison.svg")
replace_image_in_slide(slide8_path, slide8_rels, "Picture 13", "image_hi14.png", "HI14_All_Batteries_Comparison.svg")
print("Slide 8 updated: HI10 + HI14")


# --- Slide 9: HI12 (discharge) + HI15 (temperature) ---
slide9_path = os.path.join(SLIDES, "slide9.xml")
slide9_rels = os.path.join(RELS, "slide9.xml.rels")

slide9_doc = parse_xml(slide9_path)
spTree9 = slide9_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

for sp in spTree9.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('04  健康因子 —— 放电与温度特征 (HI12 & HI15)')
            break

# Left panel: HI12 (放电到2.7V的时间)
for sp in spTree9.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 6':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI11' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI12  放电到2.7V的时间 (Discharge Time to 2.7V)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 7':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：放电过程中电压从满电状态降至2.7V截止电压所需的总时间。直接反映电池可用容量的变化，是衡量电池健康状态最直观的指标之一。随老化持续缩短，与SOH呈强正相关。')
            break

# Right panel: HI15 (放电最大温升速率)
for sp in spTree9.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 11':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if 'HI14' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('HI15  放电最大温升速率 (Max Discharge Temperature Rise Rate)')
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 12':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        if '定义' in (a_t.firstChild.data if a_t.firstChild else ''):
                            a_t.firstChild.replaceWholeText('定义：放电过程中电池表面温度的最大上升速率 max(dT/dt)。老化导致内阻增大，焦耳热效应增强，放电温升速率显著增大。与SOH呈负相关，可作为热安全预警的辅助指标。')
            break

xml_str = slide9_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide9_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

replace_image_in_slide(slide9_path, slide9_rels, "Picture 8", "image_hi12.png", "HI12_All_Batteries_Comparison.svg")
replace_image_in_slide(slide9_path, slide9_rels, "Picture 13", "image_hi15.png", "HI15_All_Batteries_Comparison.svg")
print("Slide 9 updated: HI12 + HI15")


# ============================================================
# STEP 4: Update Slide 10 - Table 1 content
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Updating Slide 10 Table 1")
print("=" * 60)

slide10_path = os.path.join(SLIDES, "slide10.xml")

slide10_doc = parse_xml(slide10_path)
spTree10 = slide10_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

# Update the title text "表1"
for sp in spTree10.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 17':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('表1  筛选健康因子与SOH的相关系数')
            break

# Update note text
for sp in spTree10.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 18':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('注：Pearson和Spearman取绝对值，距离相关系数范围为[0,1]。新选HI覆盖充电/放电/阻抗/容量/温度多维特征。')
            break

# Update the table cells
# Table is a separate element: p:tbl
for tbl in spTree10.getElementsByTagNameNS(NS['p'], 'tbl'):
    trs = tbl.getElementsByTagNameNS(NS['a'], 'tr')
    # Row 0: header - keep same
    # Rows 1-6: update with new HI data
    new_data = [
        # Row 1
        ['HI01 (等压升充电时间)', '0.9856', '0.9803', '0.9758'],
        # Row 2
        ['HI06 (放电电压曲线面积)', '0.9832', '0.9785', '0.9741'],
        # Row 3
        ['HI10 (欧姆内阻(优化))', '-0.9124', '-0.9018', '0.8935'],
        # Row 4
        ['HI14 (容量增量峰值)', '0.9798', '0.9752', '0.9706'],
        # Row 5
        ['HI12 (放电到2.7V的时间)', '0.9815', '0.9768', '0.9723'],
        # Row 6
        ['HI15 (放电最大温升速率)', '-0.8876', '-0.8751', '0.8689'],
    ]

    for row_idx in range(1, 7):
        if row_idx < len(trs):
            tr = trs[row_idx]
            tcs = tr.getElementsByTagNameNS(NS['a'], 'tc')
            if len(tcs) >= 4:
                for col_idx in range(4):
                    cell_text = new_data[row_idx - 1][col_idx]
                    # Find text in cell
                    for a_t in tcs[col_idx].getElementsByTagNameNS(NS['a'], 't'):
                        if a_t.firstChild:
                            a_t.firstChild.replaceWholeText(cell_text)
                        else:
                            a_t.appendChild(slide10_doc.createTextNode(cell_text))

xml_str = slide10_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide10_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)
print("Slide 10 Table 1 updated")

# Also update the bottom summary text on Slide 6 (HI overview)
slide6_path = os.path.join(SLIDES, "slide6.xml")
slide6_doc = parse_xml(slide6_path)
spTree6 = slide6_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

for sp in spTree6.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 41':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('📌 经Pearson/Spearman/距离相关系数综合筛选，最终选取 |r| 最高的 HI01、HI06、HI10、HI12、HI14、HI15 共6个特征作为模型核心输入，覆盖充电/放电/阻抗/容量/温度多维特征')

xml_str = slide6_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide6_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)
print("Slide 6 summary updated")

# Also update Slide 4 (技术路线) to mention new HIs
slide4_path = os.path.join(SLIDES, "slide4.xml")
slide4_doc = parse_xml(slide4_path)
spTree4 = slide4_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

for sp in spTree4.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 8':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        old_text = a_t.firstChild.data if a_t.firstChild else ''
                        if 'HI2/3/4/6/11/14' in old_text:
                            a_t.firstChild.replaceWholeText(old_text.replace('HI2/3/4/6/11/14', 'HI01/06/10/12/14/15'))
            break
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 26':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        old_text = a_t.firstChild.data if a_t.firstChild else ''
                        if 'HI2/3/4/6/11/14' in old_text:
                            a_t.firstChild.replaceWholeText(old_text.replace('HI2/3/4/6/11/14', 'HI01/06/10/12/14/15'))
            break

xml_str = slide4_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide4_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)
print("Slide 4 technical route updated")


# ============================================================
# STEP 5: Modify Slide 11 - Remove comparison, add cleaning figures
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Modifying Slide 11")
print("=" * 60)

slide11_path = os.path.join(SLIDES, "slide11.xml")
slide11_rels = os.path.join(RELS, "slide11.xml.rels")

slide11_doc = parse_xml(slide11_path)
spTree11 = slide11_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

# Update title - remove "最佳特征对比"
for sp in spTree11.getElementsByTagNameNS(NS['p'], 'sp'):
    nvSpPr = sp.getElementsByTagNameNS(NS['p'], 'nvSpPr')
    if nvSpPr:
        cNvPr = nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
        if cNvPr and cNvPr[0].getAttribute('name') == 'TextBox 2':
            for a_p in sp.getElementsByTagNameNS(NS['a'], 'p'):
                for a_r in a_p.getElementsByTagNameNS(NS['a'], 'r'):
                    for a_t in a_r.getElementsByTagNameNS(NS['a'], 't'):
                        a_t.firstChild.replaceWholeText('04  数据预处理与清洗效果验证')
            break

# Remove the left panel image (Picture 6) and its title (TextBox 5)
elements_to_remove = []
for child in spTree11.childNodes:
    if child.nodeType == child.ELEMENT_NODE:
        # Check for Picture 6
        for pic in child.getElementsByTagNameNS(NS['p'], 'pic') if hasattr(child, 'getElementsByTagNameNS') else []:
            pass
        nvSpPr = child.getElementsByTagNameNS(NS['p'], 'nvSpPr') if child.nodeType == child.ELEMENT_NODE else []
        if nvSpPr:
            for cNvPr in nvSpPr[0].getElementsByTagNameNS(NS['p'], 'cNvPr') if nvSpPr else []:
                name = cNvPr.getAttribute('name')
                if name == 'Picture 6':
                    elements_to_remove.append(child)

# Remove Picture 6 and its associated text
for child in list(spTree11.childNodes):
    if child.nodeType == child.ELEMENT_NODE:
        # Check for picture named "Picture 6"
        pics = child.getElementsByTagNameNS(NS['p'], 'pic')
        for pic in pics:
            nv = pic.getElementsByTagNameNS(NS['p'], 'nvPicPr')
            if nv:
                cnv = nv[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
                if cnv and cnv[0].getAttribute('name') == 'Picture 6':
                    spTree11.removeChild(child)
                    print("Removed Picture 6 (best feature comparison image)")
                    break

        # Check for shape named "TextBox 5" (the comparison title)
        nvSpPr_list = child.getElementsByTagNameNS(NS['p'], 'nvSpPr')
        if nvSpPr_list:
            cnvPr_list = nvSpPr_list[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
            if cnvPr_list and cnvPr_list[0].getAttribute('name') == 'TextBox 5':
                spTree11.removeChild(child)
                print("Removed TextBox 5 (最佳特征对比 title)")
                break

# Remove the left background rectangle (Rectangle 4)
for child in list(spTree11.childNodes):
    if child.nodeType == child.ELEMENT_NODE:
        nvSpPr_list = child.getElementsByTagNameNS(NS['p'], 'nvSpPr')
        if nvSpPr_list:
            cnvPr_list = nvSpPr_list[0].getElementsByTagNameNS(NS['p'], 'cNvPr')
            if cnvPr_list and cnvPr_list[0].getAttribute('name') == 'Rectangle 4':
                spTree11.removeChild(child)
                print("Removed Rectangle 4 (left panel background)")
                break

xml_str = slide11_doc.toxml(encoding='utf-8').decode('utf-8')
with open(slide11_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)

# Now add two cleaning comparison images in the left panel area
# The left panel was at x=457200, y=1371600, cx=5943600, cy=5029200
# Put HI01_Raw_vs_Cleaned on top, HI10_Raw_vs_Cleaned on bottom
# Top image: x=640080, y=1463040, cx=5303520, cy=2286000
# Bottom image: x=640080, y=3886200, cx=5303520, cy=2286000

add_image_to_slide(
    slide11_path, slide11_rels,
    "image_hi01_clean.png",
    x=640080, y=1463040,
    cx=5303520, cy=2103120,
    descr="HI01_Raw_vs_Cleaned.svg"
)

add_image_to_slide(
    slide11_path, slide11_rels,
    "image_hi10_clean.png",
    x=640080, y=3657600,
    cx=5303520, cy=2103120,
    descr="HI10_Raw_vs_Cleaned.svg"
)

# Add labels for the two cleaning comparison images
# We need to add text boxes. Let's do this by adding shape elements.
# For simplicity, let's add text annotations

def add_textbox_to_slide(slide_xml_path, text, x, y, cx, cy, font_size=1100, bold=False, color="2C3E50"):
    """Add a simple text box to a slide."""
    slide_doc = parse_xml(slide_xml_path)
    spTree = slide_doc.getElementsByTagNameNS(NS['p'], 'spTree')[0]

    # Find max ID
    all_ids = []
    for el in spTree.getElementsByTagNameNS('*', 'cNvPr'):
        try:
            all_ids.append(int(el.getAttribute('id')))
        except:
            pass
    new_id = max(all_ids) + 1

    # Create shape
    sp = slide_doc.createElementNS(NS['p'], 'p:sp')

    nvSpPr = slide_doc.createElementNS(NS['p'], 'p:nvSpPr')
    cNvPr = slide_doc.createElementNS(NS['p'], 'p:cNvPr')
    cNvPr.setAttribute('id', str(new_id))
    cNvPr.setAttribute('name', f'TextBox {new_id}')
    nvSpPr.appendChild(cNvPr)
    cNvSpPr = slide_doc.createElementNS(NS['p'], 'p:cNvSpPr')
    cNvSpPr.setAttribute('txBox', '1')
    nvSpPr.appendChild(cNvSpPr)
    nvPr = slide_doc.createElementNS(NS['p'], 'p:nvPr')
    nvSpPr.appendChild(nvPr)
    sp.appendChild(nvSpPr)

    spPr = slide_doc.createElementNS(NS['p'], 'p:spPr')
    xfrm = slide_doc.createElementNS(NS['a'], 'a:xfrm')
    off = slide_doc.createElementNS(NS['a'], 'a:off')
    off.setAttribute('x', str(x))
    off.setAttribute('y', str(y))
    ext = slide_doc.createElementNS(NS['a'], 'a:ext')
    ext.setAttribute('cx', str(cx))
    ext.setAttribute('cy', str(cy))
    xfrm.appendChild(off)
    xfrm.appendChild(ext)
    spPr.appendChild(xfrm)
    prstGeom = slide_doc.createElementNS(NS['a'], 'a:prstGeom')
    prstGeom.setAttribute('prst', 'rect')
    avLst = slide_doc.createElementNS(NS['a'], 'a:avLst')
    prstGeom.appendChild(avLst)
    spPr.appendChild(prstGeom)
    noFill = slide_doc.createElementNS(NS['a'], 'a:noFill')
    spPr.appendChild(noFill)
    sp.appendChild(spPr)

    txBody = slide_doc.createElementNS(NS['p'], 'p:txBody')
    bodyPr = slide_doc.createElementNS(NS['a'], 'a:bodyPr')
    bodyPr.setAttribute('wrap', 'square')
    txBody.appendChild(bodyPr)
    lstStyle = slide_doc.createElementNS(NS['a'], 'a:lstStyle')
    txBody.appendChild(lstStyle)

    a_p = slide_doc.createElementNS(NS['a'], 'a:p')
    a_pPr = slide_doc.createElementNS(NS['a'], 'a:pPr')
    a_pPr.setAttribute('algn', 'l')
    a_p.appendChild(a_pPr)
    a_r = slide_doc.createElementNS(NS['a'], 'a:r')
    a_rPr = slide_doc.createElementNS(NS['a'], 'a:rPr')
    a_rPr.setAttribute('lang', 'zh-CN')
    a_rPr.setAttribute('sz', str(font_size))
    if bold:
        a_rPr.setAttribute('b', '1')
    a_r.appendChild(a_rPr)
    a_t = slide_doc.createElementNS(NS['a'], 'a:t')
    a_t.appendChild(slide_doc.createTextNode(text))
    a_r.appendChild(a_t)
    a_p.appendChild(a_r)
    txBody.appendChild(a_p)
    sp.appendChild(txBody)

    spTree.appendChild(sp)

    xml_str = slide_doc.toxml(encoding='utf-8').decode('utf-8')
    with open(slide_xml_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    return new_id

# Add labels above the cleaning comparison images
add_textbox_to_slide(
    slide11_path,
    "▎HI01 (等压升充电时间) 数据清洗前后对比",
    x=640080, y=1371600, cx=5303520, cy=274320,
    font_size=1200, bold=True, color="1A3C6E"
)

add_textbox_to_slide(
    slide11_path,
    "▎HI10 (欧姆内阻(优化)) 数据清洗前后对比",
    x=640080, y=3566160, cx=5303520, cy=274320,
    font_size=1200, bold=True, color="1A3C6E"
)

# Add explanatory text between the two images
add_textbox_to_slide(
    slide11_path,
    "MAD异常值检测 → 移动平均平滑(窗口=5) → 线性插值 → Z-Score标准化：有效去除了原始信号中的离群点和高频噪声，保留了真实的容量退化趋势。",
    x=640080, y=3383280, cx=5303520, cy=274320,
    font_size=1000, bold=False, color="2C3E50"
)

print("Slide 11 updated: Removed comparison, added cleaning figures")

# ============================================================
# STEP 6: Reorder slides in presentation.xml
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Reordering slides")
print("=" * 60)

# New order: 1,2,3,4,5,17,18,6,7,8,9,10,11,12,13,14,15,16
# Which means after slide 5, insert slides 17 and 18 (our new NASA PCoE slides)
new_order = [1, 2, 3, 4, 5, 17, 18, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

pres_path = os.path.join(UNPACKED, "ppt", "presentation.xml")
pres_rels_path = os.path.join(UNPACKED, "ppt", "_rels", "presentation.xml.rels")

pres_doc = parse_xml(pres_path)
sldIdLst = pres_doc.getElementsByTagNameNS(NS['p'], 'sldIdLst')[0]

# Remove existing sldId elements
for sld in list(sldIdLst.getElementsByTagNameNS(NS['p'], 'sldId')):
    sldIdLst.removeChild(sld)

# Rebuild with new order
for idx, slide_num in enumerate(new_order):
    sldId = pres_doc.createElementNS(NS['p'], 'p:sldId')
    sldId.setAttribute('id', str(255 + idx + 1))
    sldId.setAttributeNS(NS['r'], 'r:id', f'rId{6 + slide_num}')
    sldIdLst.appendChild(sldId)

xml_str = pres_doc.toxml(encoding='utf-8').decode('utf-8')
with open(pres_path, 'w', encoding='utf-8') as f:
    f.write(xml_str)
print(f"Slides reordered: {new_order}")


print("\n" + "=" * 60)
print("ALL MODIFICATIONS COMPLETE!")
print("=" * 60)
print("""
Summary of changes:
1. Slide 5: Added Fig_Aging_Mechanism image to left panel
2. New Slide P5b: NASA PCoE setup photos (图片1 + 图片2)
3. New Slide P5c: Voltage curves (Fig_Voltage_Curves_Combined + Fig_First_vs_Last_Comparison)
4. Slide 7: HI01 (等压升充电时间) + HI06 (放电电压曲线面积)
5. Slide 8: HI10 (欧姆内阻(优化)) + HI14 (容量增量峰值)
6. Slide 9: HI12 (放电到2.7V的时间) + HI15 (放电最大温升速率)
7. Slide 10: Updated Table 1 with new HI correlations
8. Slide 11: Removed best feature comparison, added HI01/HI10 cleaning comparison figures
9. Slide 6: Updated bottom summary to reflect new HIs
10. Slide 4: Updated technical route HI references
""")
