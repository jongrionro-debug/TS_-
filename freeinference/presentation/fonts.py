"""Korean font for the charts: Noto Sans KR or NanumGothic if installed, else matplotlib's default."""
import glob
from matplotlib import font_manager as fm

FAMILY = "DejaVu Sans"
for pattern, family in (("/root/.fonts/NotoSansKR-*.ttf", "Noto Sans KR"),
                        ("/usr/share/fonts/truetype/nanum/NanumGothic*.ttf", "NanumGothic")):
    found = sorted(glob.glob(pattern))
    if found:
        for path in found:
            fm.fontManager.addfont(path)
        FAMILY = family
        break
