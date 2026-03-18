import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
import os
import io
from datetime import datetime

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Classifier",
    page_icon="🧠",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    h1 { color: #e0e6f0 !important; font-family: 'Georgia', serif; }
    h3, h4 { color: #c5cee0 !important; }
    .result-card {
        background: #1a1f2e; border-radius: 12px;
        padding: 20px; border: 1px solid #2a3045; margin-top: 10px;
    }
    [data-testid="stMetricValue"] {
        font-size: 2rem !important; color: #4fc3f7 !important; font-weight: bold;
    }
    .conf-label { font-size: 13px; color: #8a94a6; margin-bottom: 3px; }
    [data-testid="stSidebar"] { background-color: #13171f; }
    [data-testid="stSidebar"] * { color: #c5cee0 !important; }
    .disclaimer {
        background: #1e1a0f; border-left: 4px solid #f0a500;
        border-radius: 6px; padding: 14px 18px;
        color: #d4b86a; font-size: 13px; margin-top: 20px;
    }
    .footer {
        text-align: center; color: #4a5568; font-size: 12px;
        margin-top: 30px; padding-top: 10px; border-top: 1px solid #1e2433;
    }
    .badge-glioma     { background:#4a1a1a; color:#ff6b6b; border:1px solid #ff6b6b; }
    .badge-meningioma { background:#2a2a0f; color:#ffd166; border:1px solid #ffd166; }
    .badge-pituitary  { background:#1a0a2e; color:#b98aff; border:1px solid #b98aff; }
    .badge-notumor    { background:#0a2a1a; color:#06d6a0; border:1px solid #06d6a0; }
    .badge {
        display:inline-block; padding:6px 16px; border-radius:20px;
        font-weight:bold; font-size:15px; margin-bottom:10px;
    }
    .prob-bar-wrap { margin: 4px 0; }
    .prob-bar-bg {
        background:#1e2433; border-radius:6px; height:18px;
        position:relative; overflow:hidden;
    }
    .prob-bar-fill { height:100%; border-radius:6px; transition: width 0.5s ease; }
    .prob-bar-text {
        position:absolute; right:8px; top:0; height:18px;
        line-height:18px; font-size:11px; color:#fff; font-weight:600;
    }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES     = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
IMG_SIZE        = 224
WEIGHTS_FILE    = 'resnet_weights.weights.h5'
LOW_CONF_THRESH = 60.0

CLASS_INFO = {
    'Glioma': {
        'icon': '🔴',
        'badge_class': 'badge-glioma',
        'desc': 'A tumor originating in the glial (support) cells of the brain or spinal cord. '
                'Can be low-grade (slow growing) or high-grade (aggressive).',
    },
    'Meningioma': {
        'icon': '🟠',
        'badge_class': 'badge-meningioma',
        'desc': 'A tumor arising from the meninges — the membranes surrounding the brain and '
                'spinal cord. Usually benign and slow-growing.',
    },
    'Pituitary': {
        'icon': '🟣',
        'badge_class': 'badge-pituitary',
        'desc': 'A tumor in the pituitary gland at the base of the brain. Most are benign '
                'adenomas that can affect hormone production.',
    },
    'No Tumor': {
        'icon': '✅',
        'badge_class': 'badge-notumor',
        'desc': 'No signs of a brain tumor were detected in this MRI scan.',
    },
}

BAR_COLORS = {
    'Glioma':     '#ff6b6b',
    'Meningioma': '#ffd166',
    'Pituitary':  '#b98aff',
    'No Tumor':   '#06d6a0',
}

# ── Detailed Report Content per Class ─────────────────────────────────────────
REPORT_INFO = {
    'Glioma': {
        'overview': (
            'Gliomas are tumors that arise from glial cells in the brain or spinal cord. '
            'They are classified by grade (I-IV), with Grade IV (Glioblastoma) being the most '
            'aggressive. Early diagnosis and specialist referral are critical for optimal outcomes.'
        ),
        'next_steps': [
            'Consult a Neurologist or Neuro-oncologist immediately for further evaluation.',
            'Schedule an advanced MRI with contrast (Gadolinium) and possibly an MR Spectroscopy.',
            'A biopsy or surgical resection may be recommended to confirm tumor grade.',
            'Discuss treatment options: surgery, radiation therapy, and/or chemotherapy (e.g., Temozolomide).',
            'Get a second opinion from a specialist at a tertiary cancer center.',
            'Undergo blood tests and neurological assessments as advised by your doctor.',
        ],
        'precautions': [
            'Avoid driving or operating heavy machinery until cleared by your doctor.',
            'Do not ignore symptoms like persistent headaches, seizures, or vision changes.',
            'Avoid stress and ensure adequate sleep to support neurological health.',
            'Follow a nutritious diet rich in antioxidants and omega-3 fatty acids.',
            'Limit alcohol consumption and avoid smoking entirely.',
            'Keep all follow-up appointments and monitor for any new or worsening symptoms.',
            'Inform family members so they can provide support and watch for behavioral changes.',
        ],
        'lifestyle': [
            'Engage in light physical activity as tolerated and approved by your doctor.',
            'Consider joining a brain tumor support group for mental and emotional well-being.',
            'Maintain open communication with your healthcare team about all medications.',
            'Practice stress-reduction techniques such as meditation or gentle yoga.',
        ],
        'warning_signs': [
            'Sudden severe headache (thunderclap headache)',
            'New onset seizures or worsening of existing seizures',
            'Sudden weakness or numbness in limbs',
            'Sudden vision or speech problems',
            'Loss of consciousness - call emergency services immediately',
        ],
    },
    'Meningioma': {
        'overview': (
            'Meningiomas arise from the meninges - the protective membranes surrounding the brain '
            'and spinal cord. The majority (over 90%) are benign (Grade I) and slow-growing. '
            'Many are discovered incidentally and may only require observation ("watchful waiting").'
        ),
        'next_steps': [
            'Consult a Neurosurgeon or Neurologist for a clinical evaluation.',
            'An MRI with contrast is recommended to assess tumor size, location, and involvement.',
            'Small, asymptomatic meningiomas may be managed with regular MRI monitoring (every 6-12 months).',
            'Larger or symptomatic tumors may require surgical removal or stereotactic radiosurgery (Gamma Knife).',
            'Discuss the risks and benefits of each treatment option with your specialist.',
            'Hormonal evaluation may be advised, as meningiomas can be hormone-sensitive.',
        ],
        'precautions': [
            'Avoid prolonged use of oral contraceptives or hormone replacement therapy without medical advice.',
            'Protect yourself from head injuries; wear helmets during sports activities.',
            'Do not self-medicate with steroids or anti-inflammatory drugs without a prescription.',
            'Avoid overexertion and activities that significantly raise intracranial pressure.',
            'Limit exposure to ionizing radiation (e.g., unnecessary CT scans).',
            'Adhere strictly to the monitoring schedule recommended by your doctor.',
        ],
        'lifestyle': [
            'Maintain a healthy weight; obesity may influence meningioma growth.',
            'Eat a balanced diet rich in vegetables, fruits, and whole grains.',
            'Stay physically active with low-impact exercises like walking or swimming.',
            'Manage stress effectively, as chronic stress can suppress immune function.',
        ],
        'warning_signs': [
            'Increasing or new onset headaches, especially in the morning',
            'Vision or hearing changes',
            'Memory loss or personality changes',
            'Weakness or numbness in arms or legs',
            'Balance problems or difficulty walking - seek medical attention promptly',
        ],
    },
    'Pituitary': {
        'overview': (
            'Pituitary tumors (adenomas) develop in the pituitary gland at the base of the brain. '
            'Most are benign and non-cancerous. They are classified as functioning (hormone-secreting) '
            'or non-functioning. Treatment outcomes are generally very favorable with proper management.'
        ),
        'next_steps': [
            'Consult an Endocrinologist and Neurosurgeon as a first step.',
            'A dedicated pituitary MRI (with thin-slice gadolinium contrast) is recommended.',
            'Comprehensive hormonal blood panel: Prolactin, GH, IGF-1, ACTH, Cortisol, TSH, FSH, LH.',
            'Visual field testing (perimetry) to check for optic nerve compression.',
            'Treatment options include medication (e.g., dopamine agonists for prolactinomas), '
            'trans-sphenoidal surgery, or radiation therapy.',
            'Work with a multidisciplinary team including endocrinology, neurosurgery, and ophthalmology.',
        ],
        'precautions': [
            'Do not abruptly stop any hormone replacement medications without doctor guidance.',
            'Monitor for symptoms of hormonal imbalance: unusual weight changes, fatigue, or mood swings.',
            'Avoid activities with high risk of head trauma.',
            'Inform all healthcare providers about your pituitary condition before any procedures.',
            'Women should discuss the impact on fertility and pregnancy with their endocrinologist.',
            'Avoid stress, as it can exacerbate hormonal fluctuations.',
        ],
        'lifestyle': [
            'Monitor blood pressure regularly, especially if cortisol or growth hormone levels are abnormal.',
            'Maintain a balanced diet tailored to your hormonal status (e.g., low-sodium if Cushings suspected).',
            'Prioritize sleep; pituitary hormones are closely tied to circadian rhythm.',
            'Engage in moderate exercise; avoid extreme endurance sports without clearance.',
        ],
        'warning_signs': [
            'Sudden severe headache with visual loss (pituitary apoplexy - EMERGENCY)',
            'Rapid vision deterioration or double vision',
            'Extreme fatigue, nausea, or low blood pressure (adrenal crisis)',
            'Unusual rapid weight gain or loss',
            'Cessation of menstruation or new erectile dysfunction - report to your doctor',
        ],
    },
    'No Tumor': {
        'overview': (
            'The AI model did not detect signs of a brain tumor in this MRI scan. '
            'This is a positive finding; however, it is important to remember that this tool '
            'is for educational purposes only and should not replace a professional radiological assessment.'
        ),
        'next_steps': [
            'Share these results with your treating physician for professional interpretation.',
            'If you have ongoing symptoms, request a formal radiologist review of the original MRI.',
            'Continue with any recommended routine health check-ups.',
            'If symptoms persist (headaches, dizziness, vision changes), investigate other possible causes.',
            'Follow your doctor\'s advice regarding any further investigations.',
        ],
        'precautions': [
            'Do not use this AI result as a definitive clinical diagnosis.',
            'Always have MRI scans reviewed by a qualified radiologist.',
            'Do not ignore persistent neurological symptoms, even with a negative AI result.',
            'Maintain regular health screenings as advised by your physician.',
        ],
        'lifestyle': [
            'Maintain a brain-healthy lifestyle: regular exercise, balanced diet, and adequate sleep.',
            'Manage cardiovascular risk factors (blood pressure, cholesterol, diabetes).',
            'Avoid smoking and limit alcohol consumption.',
            'Engage in mentally stimulating activities to support long-term brain health.',
        ],
        'warning_signs': [
            'New or worsening headaches that are different in character',
            'Seizures of any kind',
            'Sudden weakness, numbness, or speech difficulty',
            'Unexplained personality or memory changes - consult a doctor promptly',
        ],
    },
}

# ── MRI Validation ────────────────────────────────────────────────────────────
def is_mri_scan(image: Image.Image, color_threshold: float = 18.0) -> tuple[bool, float]:
    img_array   = np.array(image.resize((128, 128)), dtype=np.float32)
    r, g, b     = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
    color_score = (np.mean(np.abs(r - g)) + np.mean(np.abs(r - b)) + np.mean(np.abs(g - b))) / 3.0
    return color_score <= color_threshold, color_score

# ── PDF Report Generator ──────────────────────────────────────────────────────
def generate_pdf_report(
    predicted_class: str,
    confidence: float,
    all_probs: dict,
    filename: str,
    img_dims: tuple
) -> bytes:
    """Generate a professional PDF diagnostic report using ReportLab."""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=20*mm, leftMargin=20*mm,
        topMargin=18*mm, bottomMargin=18*mm,
    )

    # Colour palette
    DARK_BLUE   = colors.HexColor('#0d1b2a')
    MID_BLUE    = colors.HexColor('#1b3a5c')
    LIGHT_GREY  = colors.HexColor('#f0f4f8')
    MID_GREY    = colors.HexColor('#d0d8e4')
    TEXT_DARK   = colors.HexColor('#1a202c')
    TEXT_MED    = colors.HexColor('#4a5568')
    WARNING_RED = colors.HexColor('#c53030')

    CLASS_ACCENT = {
        'Glioma':     colors.HexColor('#c53030'),
        'Meningioma': colors.HexColor('#b7791f'),
        'Pituitary':  colors.HexColor('#6b46c1'),
        'No Tumor':   colors.HexColor('#276749'),
    }
    accent_color = CLASS_ACCENT.get(predicted_class, MID_BLUE)

    # Styles
    def S(name, **kw):
        return ParagraphStyle(name, **kw)

    style_h1      = S('H1',  fontSize=20, textColor=colors.white,   fontName='Helvetica-Bold', alignment=TA_CENTER)
    style_sub     = S('Sub', fontSize=9,  textColor=colors.HexColor('#a0aec0'), fontName='Helvetica', alignment=TA_CENTER)
    style_section = S('Sec', fontSize=12, textColor=MID_BLUE,        fontName='Helvetica-Bold', spaceBefore=8, spaceAfter=3)
    style_body    = S('Bod', fontSize=9.5, textColor=TEXT_DARK,      fontName='Helvetica', leading=14, spaceAfter=3, alignment=TA_JUSTIFY)
    style_bullet  = S('Bul', fontSize=9.5, textColor=TEXT_DARK,      fontName='Helvetica', leading=14, leftIndent=10, spaceAfter=2)
    style_warning = S('War', fontSize=9,  textColor=WARNING_RED,     fontName='Helvetica-Bold', leading=13, spaceAfter=2)
    style_disc    = S('Dis', fontSize=8,  textColor=TEXT_MED,        fontName='Helvetica-Oblique', leading=11, alignment=TA_CENTER)
    style_label   = S('Lab', fontSize=9,  textColor=TEXT_MED,        fontName='Helvetica')
    style_value   = S('Val', fontSize=9,  textColor=TEXT_DARK,       fontName='Helvetica-Bold')
    style_res     = S('Res', fontSize=16, textColor=colors.white,    fontName='Helvetica-Bold', alignment=TA_CENTER)
    style_conf    = S('Cnf', fontSize=11, textColor=colors.HexColor('#e2e8f0'), fontName='Helvetica', alignment=TA_CENTER)

    info  = REPORT_INFO[predicted_class]
    rinfo = CLASS_INFO[predicted_class]
    story = []
    W     = A4[0] - 40*mm  # usable width

    # ── Header ────────────────────────────────────────────────────────────────
    header_table = Table(
        [[Paragraph('Brain Tumor MRI - Diagnostic Report', style_h1)]],
        colWidths=[W]
    )
    header_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), DARK_BLUE),
        ('TOPPADDING',    (0,0), (-1,-1), 14),
        ('BOTTOMPADDING', (0,0), (-1,-1), 14),
        ('LEFTPADDING',   (0,0), (-1,-1), 12),
        ('RIGHTPADDING',  (0,0), (-1,-1), 12),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 5*mm))

    # ── Meta Info ─────────────────────────────────────────────────────────────
    now = datetime.now()
    meta_rows = [
        [Paragraph('Report Date', style_label), Paragraph(now.strftime('%d %B %Y'), style_value),
         Paragraph('Report Time', style_label), Paragraph(now.strftime('%I:%M %p'),  style_value)],
        [Paragraph('Image File',  style_label), Paragraph(filename,                  style_value),
         Paragraph('Image Size',  style_label), Paragraph(f'{img_dims[0]} x {img_dims[1]} px', style_value)],
        [Paragraph('Model Used',  style_label), Paragraph('ResNet50 Transfer Learning', style_value),
         Paragraph('Input Size',  style_label), Paragraph('224 x 224 px',            style_value)],
    ]
    meta_table = Table(meta_rows, colWidths=[W*0.18, W*0.32, W*0.18, W*0.32])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), LIGHT_GREY),
        ('GRID',          (0,0), (-1,-1), 0.4, MID_GREY),
        ('TOPPADDING',    (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING',   (0,0), (-1,-1), 7),
        ('RIGHTPADDING',  (0,0), (-1,-1), 7),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 5*mm))

    # ── Result Banner ─────────────────────────────────────────────────────────
    result_label = 'No Tumor Detected' if predicted_class == 'No Tumor' else f'Tumor Detected: {predicted_class}'
    result_table = Table(
        [[Paragraph(result_label, style_res),
          Paragraph(f'Model Confidence: {confidence:.1f}%', style_conf)]],
        colWidths=[W*0.65, W*0.35]
    )
    result_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), accent_color),
        ('TOPPADDING',    (0,0), (-1,-1), 12),
        ('BOTTOMPADDING', (0,0), (-1,-1), 12),
        ('LEFTPADDING',   (0,0), (-1,-1), 12),
        ('RIGHTPADDING',  (0,0), (-1,-1), 12),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 4*mm))

    if confidence < LOW_CONF_THRESH:
        story.append(Paragraph(
            f'WARNING: Low Confidence ({confidence:.1f}%) - The model prediction confidence is below '
            f'the recommended threshold of {LOW_CONF_THRESH:.0f}%. Please interpret this result with '
            'additional caution and consult a qualified medical professional.',
            style_warning
        ))
        story.append(Spacer(1, 3*mm))

    # ── Probability Table ─────────────────────────────────────────────────────
    story.append(Paragraph('Class Probability Breakdown', style_section))
    story.append(HRFlowable(width=W, thickness=1, color=MID_BLUE, spaceAfter=4))

    prob_header = [
        Paragraph('<b>Tumor Class</b>', style_value),
        Paragraph('<b>Probability</b>', style_value),
        Paragraph('<b>Confidence Bar</b>', style_value),
    ]
    prob_rows = [prob_header]
    for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        filled   = int((prob / 100) * 30)
        bar_str  = ('|' * filled) + ('.' * (30 - filled))
        is_top   = cls == predicted_class
        fn       = 'Helvetica-Bold' if is_top else 'Helvetica'
        prefix   = '>> ' if is_top else '   '
        prob_rows.append([
            Paragraph(f'{prefix}{cls}', S('pr',  fontSize=9, fontName=fn, textColor=TEXT_DARK)),
            Paragraph(f'{prob:.2f}%',   S('pr2', fontSize=9, fontName=fn, textColor=TEXT_DARK, alignment=TA_CENTER)),
            Paragraph(bar_str,          S('bar', fontSize=7, fontName='Courier',
                                          textColor=CLASS_ACCENT.get(cls, MID_BLUE))),
        ])

    prob_table = Table(prob_rows, colWidths=[W*0.30, W*0.20, W*0.50])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND',     (0,0), (-1,0),  MID_BLUE),
        ('TEXTCOLOR',      (0,0), (-1,0),  colors.white),
        ('GRID',           (0,0), (-1,-1), 0.4, MID_GREY),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, LIGHT_GREY]),
        ('TOPPADDING',     (0,0), (-1,-1), 5),
        ('BOTTOMPADDING',  (0,0), (-1,-1), 5),
        ('LEFTPADDING',    (0,0), (-1,-1), 8),
        ('RIGHTPADDING',   (0,0), (-1,-1), 8),
        ('VALIGN',         (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 5*mm))

    # Helper: section block
    def section_block(title, items, bullet='numbered', color=MID_BLUE):
        block = [
            Paragraph(title, style_section),
            HRFlowable(width=W, thickness=1, color=color, spaceAfter=4),
        ]
        if isinstance(items, str):
            block.append(Paragraph(items, style_body))
        else:
            for i, item in enumerate(items):
                prefix = f'{i+1}.  ' if bullet == 'numbered' else '  *  '
                st_use = style_warning if color == WARNING_RED else style_bullet
                block.append(Paragraph(f'{prefix}{item}', st_use))
        block.append(Spacer(1, 3*mm))
        return KeepTogether(block)

    # ── Clinical Overview ─────────────────────────────────────────────────────
    story.append(section_block('Clinical Overview', info['overview']))

    # ── Next Steps ────────────────────────────────────────────────────────────
    story.append(section_block('Recommended Next Steps', info['next_steps'], bullet='numbered'))

    # ── Precautions ───────────────────────────────────────────────────────────
    story.append(section_block('Precautions to Follow', info['precautions'], bullet='bullet'))

    # ── Lifestyle ─────────────────────────────────────────────────────────────
    story.append(section_block('Lifestyle Recommendations', info['lifestyle'], bullet='bullet'))

    # ── Warning Signs ─────────────────────────────────────────────────────────
    story.append(section_block('Warning Signs — Seek Immediate Medical Attention',
                               info['warning_signs'], bullet='bullet', color=WARNING_RED))

    # ── Disclaimer ────────────────────────────────────────────────────────────
    story.append(HRFlowable(width=W, thickness=0.5, color=MID_GREY, spaceAfter=4))
    disc_text = (
        'IMPORTANT DISCLAIMER: This report is generated by an AI-based educational tool and is '
        'NOT a substitute for professional medical advice, diagnosis, or treatment. '
        'The predictions made by this model may not be accurate and must be reviewed by a '
        'qualified medical professional (neurologist, neurosurgeon, or radiologist) before '
        'any clinical decision is made. Always seek the advice of your physician with any '
        'questions you may have regarding a medical condition.'
    )
    disc_table = Table([[Paragraph(disc_text, style_disc)]], colWidths=[W])
    disc_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), colors.HexColor('#fff3cd')),
        ('BOX',           (0,0), (-1,-1), 1, colors.HexColor('#f0a500')),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING',   (0,0), (-1,-1), 10),
        ('RIGHTPADDING',  (0,0), (-1,-1), 10),
    ]))
    story.append(disc_table)

    doc.build(story)
    return buffer.getvalue()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 About This App")
    st.markdown("""
This tool uses a **ResNet50 Transfer Learning** model trained on the
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
to classify MRI scans into four categories.

---

**Detectable Classes:**
- 🔴 Glioma
- 🟠 Meningioma
- 🟣 Pituitary Tumor
- ✅ No Tumor

---
    """)

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("# 🧠 Brain Tumor MRI Classifier")
st.markdown("Upload a Brain MRI image and the model will predict the tumor type.")
st.markdown("---")

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base_model = ResNet50(
        weights=None,
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    model.build((None, IMG_SIZE, IMG_SIZE, 3))
    model.load_weights(WEIGHTS_FILE)
    return model

if not os.path.exists(WEIGHTS_FILE):
    st.error(
        f"Model weights not found!\n"
        f"Expected file: {WEIGHTS_FILE} in the same directory as app.py.\n"
        f"Run your training notebook and save weights with:\n"
        f"model.save_weights('{WEIGHTS_FILE}')"
    )
    st.stop()

try:
    with st.spinner('Loading AI model...'):
        model = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ── Upload Image ──────────────────────────────────────────────────────────────
st.markdown("### 📤 Upload a Brain MRI Image")
uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)

# ── Prediction ────────────────────────────────────────────────────────────────
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert('RGB')
    except Exception:
        st.error("Could not open the uploaded file. Please upload a valid image.")
        st.stop()

    # MRI Validation Gate
    valid_mri, color_score = is_mri_scan(image)
    if not valid_mri:
        col_img, col_msg = st.columns([1, 1], gap="large")
        with col_img:
            st.markdown("#### 🖼️ Uploaded Image")
            st.image(image, use_container_width=True)
            st.caption(f"File: `{uploaded_file.name}` — {image.width}×{image.height} px")
        with col_msg:
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown(
                "<div style='background:#1e0f0f; border:2px solid #ff4b4b; border-radius:12px;"
                "padding:24px; margin-top:10px;'>"
                "<h3 style='color:#ff4b4b; margin-top:0;'>🚫 Invalid Image</h3>"
                "<p style='color:#e0c0c0; font-size:15px;'>"
                "The uploaded image does not appear to be a <strong>Brain MRI scan</strong>.</p>"
                "<p style='color:#c09090; font-size:13px;'>Please upload a valid grayscale "
                "Brain MRI image in <strong>JPG, JPEG, or PNG</strong> format.</p>"
                "<hr style='border-color:#3a2020;'>"
                "<p style='color:#8a6060; font-size:12px; margin-bottom:0;'>"
                "MRI scans are grayscale medical images. Colorful photos, selfies, "
                "or screenshots are not accepted.</p></div>",
                unsafe_allow_html=True
            )
        st.stop()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### 🖼️ Uploaded MRI Image")
        st.image(image, use_container_width=True)
        st.caption(f"File: `{uploaded_file.name}` — {image.width}×{image.height} px")

    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array   = np.array(img_resized, dtype=np.float32)
    img_array   = np.expand_dims(img_array, axis=0)
    img_array   = preprocess_input(img_array)

    with st.spinner('🔍 Analyzing MRI...'):
        predictions     = model.predict(img_array, verbose=0)
        predicted_idx   = int(np.argmax(predictions[0]))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence      = float(predictions[0][predicted_idx]) * 100
        all_probs       = {cls: float(predictions[0][i]) * 100
                           for i, cls in enumerate(CLASS_NAMES)}

    with col2:
        st.markdown("#### 🎯 Diagnosis Result")
        info = CLASS_INFO[predicted_class]

        st.markdown(
            f"<div class='result-card'>"
            f"<span class='badge {info['badge_class']}'>"
            f"{info['icon']}  {predicted_class}</span><br><br>"
            f"<p style='color:#c5cee0; font-size:14px;'>{info['desc']}</p>"
            f"</div>",
            unsafe_allow_html=True
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric("Model Confidence", f"{confidence:.1f}%")

        if confidence < LOW_CONF_THRESH:
            st.warning(
                f"⚠️ **Low Confidence ({confidence:.1f}%)** — The model is uncertain. "
                "Please consult a medical professional regardless of this result."
            )

        st.markdown("#### 📊 Class Probabilities")
        for i, cls in enumerate(CLASS_NAMES):
            prob        = float(predictions[0][i]) * 100
            color       = BAR_COLORS[cls]
            is_top      = (cls == predicted_class)
            label_style = "font-weight:bold; color:#fff;" if is_top else "color:#8a94a6;"
            st.markdown(
                f"<div class='prob-bar-wrap'>"
                f"<div class='conf-label' style='{label_style}'>{cls}</div>"
                f"<div class='prob-bar-bg'>"
                f"<div class='prob-bar-fill' style='width:{prob:.1f}%; background:{color};'></div>"
                f"<span class='prob-bar-text'>{prob:.1f}%</span>"
                f"</div></div>",
                unsafe_allow_html=True
            )

    # ── Download Report Section ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📄 Download Diagnostic Report")
    st.markdown(
        "Get a complete PDF report including **next steps**, **precautions**, "
        "**lifestyle recommendations**, and **warning signs** based on the AI prediction."
    )

    with st.spinner('Generating PDF report...'):
        pdf_bytes = generate_pdf_report(
            predicted_class = predicted_class,
            confidence      = confidence,
            all_probs       = all_probs,
            filename        = uploaded_file.name,
            img_dims        = (image.width, image.height),
        )

    st.download_button(
        label               = "⬇️ Download PDF Report",
        data                = pdf_bytes,
        file_name           = f"brain_tumor_report_{predicted_class.lower().replace(' ', '_')}.pdf",
        mime                = "application/pdf",
        use_container_width = True,
    )

    # ── Medical Disclaimer ────────────────────────────────────────────────────
    st.markdown(
        "<div class='disclaimer'>"
        "⚠️ <strong>Medical Disclaimer:</strong> This tool is for <strong>educational "
        "purposes only</strong> and is not a substitute for professional medical advice, "
        "diagnosis, or treatment. Always consult a qualified doctor or radiologist for "
        "proper medical evaluation."
        "</div>",
        unsafe_allow_html=True
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='footer'>🧠 Brain Tumor MRI Classifier</div>",
    unsafe_allow_html=True
)