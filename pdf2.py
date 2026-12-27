import re

import numpy as np
import pymupdf

SRC = "/Users/shenghan/codespace/baichuan/集合与存在量词/第3节 集合的基本运算（方法册+习题册）.pdf"
OUT = "/Users/shenghan/codespace/baichuan/集合与存在量词/第3节 集合的基本运算（方法册+习题册）_灰底.pdf"
GRAY = 211  # 浅灰 RGB(211, 211, 211)


def xobject_names(doc, page):
    _, value = doc.xref_get_key(page.xref, "Resources/XObject")
    return set(re.findall(r"/([^\s/<>\[\]]+)\s+\d+\s+\d+\s+R", value))


doc = pymupdf.open(SRC)

# 这份 PDF 每页是一张整页扫描图，白底已经烘焙在图片里：
# 按比例把每个像素乘以 GRAY/255 —— 白色(255)变成浅灰(211)，黑色文字/线条基本不变
for page in doc:
    for img in page.get_images(full=True):
        xref = img[0]
        before = xobject_names(doc, page)
        pix = pymupdf.Pixmap(doc, xref)
        if pix.colorspace is None or pix.n - pix.alpha != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        arr = (arr.astype(np.uint16) * GRAY // 255).astype(np.uint8)
        new_pix = pymupdf.Pixmap(pymupdf.csRGB, pix.width, pix.height, arr.tobytes(), pix.alpha)
        page.replace_image(xref, stream=new_pix.tobytes("jpg", jpg_quality=85))
        # replace_image 会额外注册一个新 XObject 资源并残留一份重复图片，清掉它
        for name in xobject_names(doc, page) - before:
            doc.xref_set_key(page.xref, f"Resources/XObject/{name}", "null")

doc.save(OUT, garbage=3, deflate=True)
doc.close()
print(f"已保存: {OUT}")

### this is for baichuan-7B-Chat, which is a 7B model trained on Chinese data. It can understand and generate Chinese text.
# this is fly
