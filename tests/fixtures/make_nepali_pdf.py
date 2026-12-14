"""Generate Nepali fixtures: a short, original Nepali explainer on attention.

Text written for this project, set in MuPDF's built-in Noto Serif Devanagari
(SIL Open Font License). Two variants from the same content:

- `nepali_sample.pdf` (plain): unshaped glyphs, so the text layer is exact
  Unicode. Used for retrieval evals and the Nepali smoke test.
- `build(shaped=True)`: laid out by the Story API with proper conjunct
  shaping. It looks right but its text layer is garbled (ligature glyphs lose
  their Unicode mapping), like many real-world Nepali PDFs. Tests use it to
  exercise the garbled-text detector and the page-image transcription fallback.

Each section is on a known page.

Run: `uv run python tests/fixtures/make_nepali_pdf.py`
"""

from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("nepali_sample.pdf")
DEVANAGARI_SCRIPT = 9  # MuPDF script id for Devanagari

PAGES: list[list[tuple[str, str]]] = [
    [
        ("title", "ध्यान संयन्त्र: ट्रान्सफर्मरको सरल व्याख्या"),
        ("meta", "परीक्षणका लागि बनाइएको कृत्रिम लेख।"),
        ("h", "सार"),
        (
            "p",
            "यो लेखले ट्रान्सफर्मर संरचनाले पुनरावृत्तिको सट्टा ध्यान संयन्त्र कसरी प्रयोग गर्छ भनेर व्याख्या गर्छ। हामी स्केल गरिएको डट-प्रोडक्ट ध्यान, बहु-शीर्ष ध्यान र स्थानगत सङ्केतनको परिचय दिन्छौँ।",
        ),
        ("h", "१ परिचय"),
        (
            "p",
            "पुनरावर्ती न्यूरल नेटवर्कले शब्दहरूलाई एक-एक गरी क्रमैसँग प्रशोधन गर्छ। प्रत्येक चरण अघिल्लो अवस्थामा निर्भर हुने भएकाले तालिमलाई समानान्तर बनाउन सकिँदैन। टाढाका शब्दहरूबीचको सम्बन्ध सिक्न पनि गाह्रो हुन्छ, किनकि ग्रेडियन्ट लामो शृङ्खलामा हराउँछ।",
        ),
        (
            "p",
            "ट्रान्सफर्मरले पुनरावृत्ति पूर्ण रूपमा हटाउँछ। प्रत्येक शब्दले एकै चरणमा अरू सबै शब्दहरूलाई हेर्छ, त्यसैले तालिम छिटो र समानान्तर हुन्छ।",
        ),
    ],
    [
        ("h", "२ स्केल गरिएको डट-प्रोडक्ट ध्यान"),
        (
            "p",
            "प्रत्येक शब्दबाट क्वेरी, की र भ्यालु भेक्टर बनाइन्छ। एउटा शब्दको क्वेरीलाई सबै शब्दका कीसँग तुलना गरिन्छ, र प्राप्त अङ्कले कुन भ्यालु कति मिसाउने भन्ने निर्णय गर्छ।",
        ),
        (
            "p",
            "अङ्कलाई की आयामको वर्गमूलले भाग गरिन्छ। ठूलो आयाममा डट-प्रोडक्टको मान धेरै ठूलो हुन्छ र सफ्टम्याक्स संतृप्त हुन्छ, जसले ग्रेडियन्टलाई लगभग शून्य बनाउँछ। वर्गमूलले भाग गर्दा अङ्कको भिन्नता एकको नजिक रहन्छ र सिकाइ स्थिर हुन्छ।",
        ),
        ("h", "३ बहु-शीर्ष ध्यान"),
        (
            "p",
            "बहु-शीर्ष ध्यानमा धेरै ध्यान कार्यहरू समानान्तर चल्छन्, प्रत्येकको आफ्नै प्रक्षेपण म्याट्रिक्स हुन्छ। फरक शीर्षहरूले वाक्यका फरक सम्बन्धहरू, जस्तै व्याकरणीय सम्बन्ध र सन्दर्भ, पक्रन सक्छन्।",
        ),
    ],
    [
        ("h", "४ स्थानगत सङ्केतन"),
        (
            "p",
            "ध्यान संयन्त्र आफैँले शब्दहरूको क्रम थाहा पाउँदैन। त्यसैले प्रत्येक शब्दको इम्बेडिङमा स्थानगत सङ्केतन जोडिन्छ। मूल डिजाइनमा फरक आवृत्तिका साइन र कोसाइन फलनहरू प्रयोग गरिन्छ।",
        ),
        ("h", "५ जटिलता र निष्कर्ष"),
        (
            "p",
            "सेल्फ-ध्यानको लागत अनुक्रमको लम्बाइको वर्गअनुसार बढ्छ, त्यसैले लामा कागजातका लागि स्मृति मुख्य बाधा बन्छ। विरल ध्यान र फ्ल्यासअटेन्सनजस्ता उपायहरूले यो लागत घटाउँछन्।",
        ),
    ],
]

CSS = """
@font-face { font-family: deva; src: url(deva.ttf); }
* { font-family: deva; }
h1 { font-size: 17pt; font-weight: bold; }
h2 { font-size: 13pt; font-weight: bold; margin-top: 8pt; }
p { font-size: 10.5pt; line-height: 1.4; }
p.meta { font-size: 9pt; }
"""


def _html(items: list[tuple[str, str]]) -> str:
    tags = {"title": "<h1>{}</h1>", "h": "<h2>{}</h2>", "meta": '<p class="meta">{}</p>'}
    return "".join(tags.get(kind, "<p>{}</p>").format(text) for kind, text in items)


def _build_shaped(out: Path) -> None:
    archive = pymupdf.Archive()
    archive.add(pymupdf.Font(script=DEVANAGARI_SCRIPT).buffer, "deva.ttf")
    writer = pymupdf.DocumentWriter(str(out))
    page_rect = pymupdf.paper_rect("a4")
    for items in PAGES:
        story = pymupdf.Story(html=_html(items), user_css=CSS, archive=archive)
        device = writer.begin_page(page_rect)
        more, _ = story.place(page_rect + (64, 64, -64, -64))
        story.draw(device)
        writer.end_page()
        if more:
            raise ValueError("page content overflows")
    writer.close()


SIZES = {"title": 17.0, "h": 13.0, "meta": 9.0, "p": 10.5}
GAPS = {"title": 6.0, "h": 4.0, "meta": 14.0, "p": 8.0}


def _build_plain(out: Path) -> None:
    font = pymupdf.Font(script=DEVANAGARI_SCRIPT)
    doc = pymupdf.open()
    for items in PAGES:
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="deva", fontbuffer=font.buffer)
        y = 64.0
        for kind, text in items:
            rect = pymupdf.Rect(64, y, 531, 778)
            left = page.insert_textbox(rect, text, fontname="deva", fontsize=SIZES[kind])
            if left < 0:
                raise ValueError(f"text overflows page: {text[:30]}")
            y += rect.height - left + GAPS[kind]
    doc.save(out, garbage=3, deflate=True)


def build(out: Path = OUT, *, shaped: bool = False) -> Path:
    """Write a fixture PDF and return its path.

    Args:
        out: Destination.
        shaped: Produce the visually correct but text-garbled variant.
    """
    (_build_shaped if shaped else _build_plain)(out)
    return out


if __name__ == "__main__":
    print("wrote", build())
