"""Arabic-English/German vocabulary trainer, organised by imported file pages."""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="مدرّب المفردات", page_icon=":material/translate:", layout="wide")

ARABIC = "العربية"
FOREIGN = "اللغة الأجنبية"
DEFAULT_VOCABULARY_FILE = Path(__file__).with_name("Merged_Vocabulary_Dictionary.xlsx")
LANGUAGES = {
    "الإنجليزية": {"code": "en", "label": "English"},
    "الألمانية": {"code": "de", "label": "Deutsch"},
}


def empty_vocabulary() -> pd.DataFrame:
    return pd.DataFrame(columns=[ARABIC, FOREIGN])


def initialise_state() -> None:
    st.session_state.setdefault("vocabulary_pages", {})
    st.session_state.setdefault("vocabulary_language", "الإنجليزية")
    st.session_state.setdefault("uploaded_signature", None)
    st.session_state.setdefault("page_results", None)


def clean_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    # PDFs often store Arabic letters in presentation-form glyphs. NFKC turns
    # them back into normal Arabic characters so they can be recognised.
    value = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", value).strip()


def make_dataframe(rows: list[tuple[object, object]]) -> pd.DataFrame:
    data = pd.DataFrame(rows, columns=[ARABIC, FOREIGN]).map(clean_cell)
    data = data[(data[ARABIC] != "") & (data[FOREIGN] != "")]
    # Remove common column headings mistakenly imported as a vocabulary row.
    data = data[~((data[ARABIC].str.contains("عرب", case=False)) & (data[FOREIGN].str.contains("english|german|لغة", case=False)))]
    return data.drop_duplicates().reset_index(drop=True)


def orient_rows(rows: list[tuple[object, object]]) -> pd.DataFrame:
    """Put Arabic in the first column even when a source file reverses columns."""
    oriented: list[tuple[object, object]] = []
    for left, right in rows:
        if re.search(r"[\u0600-\u06FF]", clean_cell(right)) and not re.search(r"[\u0600-\u06FF]", clean_cell(left)):
            oriented.append((right, left))
        else:
            oriented.append((left, right))
    return make_dataframe(oriented)


def rows_from_text(text: str) -> list[tuple[str, str]]:
    """Read common PDF/Word layouts, including whitespace-only word pairs."""
    rows: list[tuple[str, str]] = []
    lines = [clean_cell(raw_line) for raw_line in text.splitlines()]
    lines = [line for line in lines if line]

    for line in lines:
        parts = re.split(r"\s*(?:\t+|\s[-–—:]\s|\s*[,;]\s*)", line, maxsplit=1)
        has_one_arabic_side = len(parts) == 2 and (bool(re.search(r"[\u0600-\u06FF]", parts[0])) != bool(re.search(r"[\u0600-\u06FF]", parts[1])))
        if len(parts) == 2 and all(parts) and has_one_arabic_side:
            rows.append((parts[0], parts[1]))
            continue

        # Some PDFs lose table borders and leave only a space between columns.
        foreign_then_arabic = re.match(r"^(.+?)\s+([\u0600-\u06FF].+)$", line)
        arabic_then_foreign = re.match(r"^([\u0600-\u06FF].+?)\s+([A-Za-zÄÖÜäöüß].*)$", line)
        if foreign_then_arabic:
            rows.append(foreign_then_arabic.groups())
        elif arabic_then_foreign:
            rows.append(arabic_then_foreign.groups())

    if rows:
        return rows

    # Another frequent PDF layout places each foreign word and its Arabic
    # translation on adjacent lines. Pair only adjacent lines with one Arabic side.
    position = 0
    while position < len(lines) - 1:
        first, second = lines[position], lines[position + 1]
        first_is_arabic = bool(re.search(r"[\u0600-\u06FF]", first))
        second_is_arabic = bool(re.search(r"[\u0600-\u06FF]", second))
        if first_is_arabic != second_is_arabic:
            rows.append((first, second))
            position += 2
        else:
            position += 1
    return rows


def rows_from_dictionary_pdf(text: str) -> list[tuple[str, str]]:
    """Read entries such as: '60 Donkey = definition الحمار = تعريف'.

    This is the layout used by Merged_Vocabulary_Dictionary.pdf. The useful
    pair is the English headword before the first equals sign and the Arabic
    headword immediately before the next equals sign.
    """
    text = unicodedata.normalize("NFKC", text)
    entry_pattern = re.compile(r"(?:^|\n)\s*(?:\d+\s+)?([A-Za-z][A-Za-z'’ -]{0,70}?)\s*=", re.MULTILINE)
    entries = list(entry_pattern.finditer(text))
    rows: list[tuple[str, str]] = []
    for index, entry in enumerate(entries):
        section_end = entries[index + 1].start() if index + 1 < len(entries) else len(text)
        definition = text[entry.end() : section_end]
        arabic_headwords = re.findall(r"([\u0600-\u06FF][\u0600-\u06FF\s]{0,80}?)\s*=", definition)
        if arabic_headwords:
            rows.append((arabic_headwords[0], entry.group(1)))
    return rows


def extract_excel(file_bytes: bytes) -> dict[str, pd.DataFrame]:
    """Read dictionary-style sheets, including numbered rows and verb forms."""
    # ``header=None`` is important here: the bundled dictionary has a title
    # row and a separate header row before its actual vocabulary.
    sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, header=None)
    pages: dict[str, pd.DataFrame] = {}
    for sheet_name, sheet in sheets.items():
        sheet = sheet.dropna(how="all")
        if len(sheet.columns) < 2:
            continue

        cleaned = sheet.map(clean_cell)
        arabic_counts = cleaned.map(lambda value: bool(re.search(r"[\u0600-\u06FF]", value))).sum()
        arabic_column = arabic_counts.idxmax()
        if arabic_counts[arabic_column] == 0:
            continue

        # Ignore row-number columns, then keep every remaining foreign column.
        # This preserves all three forms in the verb sheets (e.g. "be — was — been").
        foreign_columns = []
        for column in cleaned.columns:
            if column == arabic_column:
                continue
            values = cleaned[column]
            non_empty = values[values != ""]
            if non_empty.empty:
                continue
            numeric_ratio = pd.to_numeric(non_empty, errors="coerce").notna().mean()
            if numeric_ratio < 0.8:
                foreign_columns.append(column)

        rows: list[tuple[str, str]] = []
        for _, row in cleaned.iterrows():
            arabic = row[arabic_column]
            foreign_parts = [row[column] for column in foreign_columns if row[column]]
            foreign = " — ".join(foreign_parts)
            # Skip the title/header rows while retaining normal Arabic phrases.
            if "المعنى بالعربية" in arabic or "العربية" in foreign.casefold():
                continue
            if arabic and foreign:
                rows.append((arabic, foreign))

        page = make_dataframe(rows)
        if not page.empty:
            pages[f"ورقة: {sheet_name}"] = page
    return pages


def extract_csv(file_bytes: bytes) -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(io.BytesIO(file_bytes)).dropna(how="all")
    if len(raw.columns) < 2:
        return {}
    page = orient_rows(list(zip(raw.iloc[:, 0], raw.iloc[:, 1])))
    return {"القائمة كاملة": page} if not page.empty else {}


def extract_word(file_bytes: bytes) -> dict[str, pd.DataFrame]:
    """Each Word table is a page; text outside tables is one additional page."""
    from docx import Document

    document = Document(io.BytesIO(file_bytes))
    pages: dict[str, pd.DataFrame] = {}
    for number, table in enumerate(document.tables, start=1):
        rows = [(row.cells[0].text, row.cells[1].text) for row in table.rows if len(row.cells) >= 2]
        page = orient_rows(rows)
        if not page.empty:
            pages[f"جدول {number}"] = page
    text_page = orient_rows(rows_from_text("\n".join(paragraph.text for paragraph in document.paragraphs)))
    if not text_page.empty:
        pages["نص المستند"] = text_page
    return pages


def extract_pdf(file_bytes: bytes) -> dict[str, pd.DataFrame]:
    """Every actual PDF page becomes a separate revision page."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))
    pages: dict[str, pd.DataFrame] = {}
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = pdf_page.extract_text() or ""
        # Prefer the dictionary-specific reader, then fall back to generic
        # two-column/line-based formats for any other PDF.
        rows = rows_from_dictionary_pdf(text) or rows_from_text(text)
        page = orient_rows(rows)
        if not page.empty:
            pages[f"الصفحة {number}"] = page
    return pages


def extract_vocabulary(uploaded_file) -> dict[str, pd.DataFrame]:
    extension = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()
    if extension in {".xlsx", ".xls"}:
        return extract_excel(content)
    if extension == ".csv":
        return extract_csv(content)
    if extension == ".docx":
        return extract_word(content)
    if extension == ".pdf":
        return extract_pdf(content)
    raise ValueError("نوع الملف غير مدعوم.")


LOCAL_SPEECH_PLAYER = st.components.v2.component(
    "local_speech_player",
    html="""
    <div class="speech-player">
      <button id="play" type="button">تشغيل النطق المحلي</button>
      <button id="stop" type="button">إيقاف</button>
      <span id="status" role="status"></span>
    </div>
    """,
    css="""
    .speech-player { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
    button { border: 0; border-radius: 0.5rem; padding: 0.55rem 0.8rem; cursor: pointer;
             background: var(--st-primary-color); color: white; font: inherit; }
    #stop { background: var(--st-secondary-background-color); color: var(--st-text-color); }
    button:disabled { cursor: not-allowed; opacity: 0.6; }
    #status { color: var(--st-text-color); font-size: 0.9rem; }
    """,
    js="""
    export default function (component) {
      const { data, parentElement } = component
      const play = parentElement.querySelector("#play")
      const stop = parentElement.querySelector("#stop")
      const status = parentElement.querySelector("#status")
      if (!play || !stop || !status) return

      if (!("speechSynthesis" in window)) {
        play.disabled = true
        stop.disabled = true
        status.textContent = "النطق المحلي غير مدعوم في هذا المتصفح."
        return
      }

      play.onclick = () => {
        const text = data?.text ?? ""
        if (!text) return
        window.speechSynthesis.cancel()
        const utterance = new SpeechSynthesisUtterance(text)
        utterance.lang = data?.language ?? "en-US"
        utterance.rate = 0.85
        utterance.onstart = () => { status.textContent = "جارٍ النطق..." }
        utterance.onend = () => { status.textContent = "انتهى النطق." }
        utterance.onerror = () => { status.textContent = "تعذر النطق المحلي؛ تحقق من دعم المتصفح للصوت." }
        window.speechSynthesis.speak(utterance)
      }
      stop.onclick = () => {
        window.speechSynthesis.cancel()
        status.textContent = "تم الإيقاف."
      }
      return () => {
        play.onclick = null
        stop.onclick = null
      }
    }
    """,
)


def local_speech_player(text: str, language_code: str, *, key: str) -> None:
    """Play text with the browser's installed voice, without an internet request."""
    LOCAL_SPEECH_PLAYER(data={"text": text, "language": language_code}, key=key)


def normalise_answer(text: str) -> str:
    return re.sub(r"[.!?،,;:’'\"-]", "", clean_cell(text).casefold())


def reset_results() -> None:
    st.session_state.page_results = None


initialise_state()

# The supplied dictionary is bundled with the app, so it is immediately ready
# for display, listening, and recitation. Uploading another file still replaces it.
if not st.session_state.vocabulary_pages and DEFAULT_VOCABULARY_FILE.exists():
    try:
        st.session_state.vocabulary_pages = extract_excel(DEFAULT_VOCABULARY_FILE.read_bytes())
        st.session_state.uploaded_signature = f"default-{DEFAULT_VOCABULARY_FILE.stat().st_mtime_ns}"
    except Exception as error:
        st.warning(f"تعذّر تحميل القاموس المرفق: {error}")

st.title("مدرّب المفردات حسب الصفحات")
st.caption("كل صفحة PDF تصبح جلسة مستقلة: استمع إلى قائمة الصفحة ثم أجب عنها كلها، وبعدها تحصل على تصحيح كامل مرة واحدة.")

with st.sidebar:
    st.header("إعدادات القائمة")
    selected_language = st.selectbox("لغة الكلمات الأجنبية", list(LANGUAGES), key="selected_language")
    if selected_language != st.session_state.vocabulary_language:
        st.session_state.vocabulary_language = selected_language
        st.session_state.vocabulary_pages = {}
        st.session_state.uploaded_signature = None
        reset_results()
    uploaded_file = st.file_uploader(
        "حمّل ملف الكلمات",
        type=["pdf", "xlsx", "xls", "csv", "docx"],
        help="PDF: كل صفحة مستقلة. Excel: كل Sheet مستقلة. Word: كل جدول مستقل.",
        key="vocabulary_upload",
    )

if uploaded_file is not None:
    signature = f"{uploaded_file.name}-{uploaded_file.size}"
    if st.session_state.uploaded_signature != signature:
        try:
            with st.spinner("جارٍ تقسيم الملف إلى صفحات..."):
                pages = extract_vocabulary(uploaded_file)
            if pages:
                st.session_state.vocabulary_pages = pages
                st.session_state.uploaded_signature = signature
                reset_results()
                total_words = sum(len(page) for page in pages.values())
                st.success(f"تم استيراد {total_words} كلمة ضمن {len(pages)} صفحة/قائمة.")
            else:
                st.warning("لم أجد كلمات قابلة للقراءة. تأكد من وجود عمودين أو سطر مثل: كلمة - ترجمة.")
        except ImportError as error:
            st.error(f"المكتبة اللازمة لقراءة هذا الملف غير مثبّتة: {error.name}.")
        except Exception as error:
            st.error(f"تعذّر قراءة الملف: {error}")

if not st.session_state.vocabulary_pages:
    st.info("حمّل ملفًا أولًا. في PDF ستظهر كل صفحة كقائمة مستقلة للتسميع.")
    starter = pd.DataFrame({ARABIC: ["مرحبا", "كتاب"], FOREIGN: ["hello", "book"]})
    manual = st.data_editor(starter, num_rows="dynamic", hide_index=True, key="manual_vocabulary")
    if st.button("استخدم الكلمات المكتوبة", type="primary", icon=":material/add:"):
        st.session_state.vocabulary_pages = {"القائمة اليدوية": orient_rows(list(manual.itertuples(index=False, name=None)))}
        reset_results()
        st.rerun()
    st.stop()

pages = st.session_state.vocabulary_pages
page_name = st.selectbox("اختر الصفحة أو القائمة للمذاكرة", list(pages), key="active_page", on_change=reset_results)
vocabulary = pages[page_name]
language = LANGUAGES[st.session_state.vocabulary_language]

st.caption(f"{page_name} — {len(vocabulary)} كلمة")
batch_size = 30
batch_count = (len(vocabulary) + batch_size - 1) // batch_size
batch_number = st.selectbox(
    "اختر مجموعة التسميع والتصحيح",
    range(1, batch_count + 1),
    format_func=lambda number: (
        f"المجموعة {number}: الكلمات {(number - 1) * batch_size + 1}–"
        f"{min(number * batch_size, len(vocabulary))}"
    ),
    key=f"batch_{page_name}",
    on_change=reset_results,
)
batch_start = (batch_number - 1) * batch_size
batch_vocabulary = vocabulary.iloc[batch_start : batch_start + batch_size]
tab_words, tab_listen, tab_quiz = st.tabs(["كلمات الصفحة", "استمع للصفحة", "سمّع الصفحة"])

with tab_words:
    st.subheader(f"عرض المجموعة {batch_number}")
    st.dataframe(batch_vocabulary, hide_index=True, height=360)
    edited = st.data_editor(
        batch_vocabulary,
        num_rows="fixed",
        hide_index=True,
        key=f"editor_{page_name}_{batch_number}",
    )
    if st.button("حفظ تعديلات هذه المجموعة", icon=":material/save:"):
        updated_vocabulary = vocabulary.copy()
        updated_vocabulary.iloc[batch_start : batch_start + len(batch_vocabulary)] = orient_rows(
            list(edited.itertuples(index=False, name=None))
        ).to_numpy()
        st.session_state.vocabulary_pages[page_name] = updated_vocabulary.reset_index(drop=True)
        reset_results()
        st.success("تم حفظ تعديلات هذه المجموعة.")

with tab_listen:
    st.subheader(f"استمع إلى المجموعة {batch_number}")
    st.write(f"سيُقرأ ترتيب الكلمات من {batch_start + 1} إلى {batch_start + len(batch_vocabulary)}.")
    st.caption("النطق المحلي هو الخيار الأساسي ولا يحتاج اتصالًا بالإنترنت.")
    foreign_text = ". ".join(batch_vocabulary[FOREIGN].tolist())
    st.markdown(f"##### كلمات {language['label']}")
    local_speech_player(
        foreign_text,
        language["code"],
        key=f"local_foreign_{page_name}_{batch_number}",
    )

with tab_quiz:
    st.subheader(f"تسميع المجموعة {batch_number}")
    st.write(f"أجب عن {len(batch_vocabulary)} كلمة، ثم اضغط التصحيح في النهاية.")
    with st.form(f"quiz_{page_name}_{batch_number}", clear_on_submit=False):
        answers: list[str] = []
        for row_number, (_, word) in enumerate(batch_vocabulary.iterrows(), start=batch_start + 1):
            answers.append(
                st.text_input(
                    f"{row_number}. {word[ARABIC]}",
                    placeholder=f"اكتبها بـ {language['label']}",
                    key=f"answer_{page_name}_{batch_number}_{row_number}",
                )
            )
        submitted = st.form_submit_button("صحّح هذه المجموعة", type="primary", icon=":material/fact_check:")

    if submitted:
        result_rows = []
        for (_, word), answer in zip(batch_vocabulary.iterrows(), answers):
            expected = word[FOREIGN]
            correct = normalise_answer(answer) == normalise_answer(expected)
            result_rows.append({ARABIC: word[ARABIC], "إجابتك": answer, "الإجابة الصحيحة": expected, "النتيجة": "✓ صحيح" if correct else "✗ خطأ"})
        st.session_state.page_results = pd.DataFrame(result_rows)

    results = st.session_state.page_results
    if results is not None:
        correct_count = int((results["النتيجة"] == "✓ صحيح").sum())
        st.metric("نتيجة المجموعة", f"{correct_count} / {len(batch_vocabulary)}")
        st.dataframe(results, hide_index=True)
        if correct_count == len(batch_vocabulary):
            st.success("ممتاز! أجبت عن المجموعة كلها بشكل صحيح.")
        else:
            st.info("راجع الكلمات الخاطئة من جدول التصحيح، ثم أعد تسميع هذه المجموعة عندما تكون جاهزًا.")
