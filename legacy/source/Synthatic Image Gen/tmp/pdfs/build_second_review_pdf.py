from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output" / "pdf" / "Synthetic_Image_Generation_Second_Review.pdf"
SAMPLES = ROOT / "results" / "figures" / "cvae_samples_by_class.png"
RECONSTRUCTIONS = ROOT / "results" / "figures" / "cvae_reconstructions.png"

PAGE_W, PAGE_H = A4
MARGIN_X = 1.55 * cm
MARGIN_TOP = 1.55 * cm
MARGIN_BOTTOM = 1.45 * cm
CONTENT_W = PAGE_W - 2 * MARGIN_X

NAVY = colors.HexColor("#123047")
BLUE = colors.HexColor("#1F6E8C")
TEAL = colors.HexColor("#2A9D8F")
PALE_BLUE = colors.HexColor("#EAF4F7")
PALE_TEAL = colors.HexColor("#E7F5F1")
INK = colors.HexColor("#1C2C35")
MUTED = colors.HexColor("#5B6B73")
LINE = colors.HexColor("#CDD9DE")


def p(text, style):
    return Paragraph(text, style)


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverKicker", parent=styles["Normal"], fontName="Helvetica-Bold",
    fontSize=10, leading=14, textColor=TEAL, alignment=TA_CENTER, spaceAfter=10,
))
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=29, leading=35, textColor=NAVY, alignment=TA_CENTER, spaceAfter=11,
))
styles.add(ParagraphStyle(
    name="CoverSub", parent=styles["Normal"], fontName="Helvetica", fontSize=12,
    leading=18, textColor=MUTED, alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=18, leading=23, textColor=NAVY, spaceBefore=2, spaceAfter=9,
))
styles.add(ParagraphStyle(
    name="Subsection", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=9, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.25,
    leading=13.2, textColor=INK, spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="Small", parent=styles["BodyText"], fontName="Helvetica", fontSize=8,
    leading=10.5, textColor=MUTED, spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="TableHead", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=8.1, leading=10, textColor=colors.white,
))
styles.add(ParagraphStyle(
    name="TableCell", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.65,
    leading=9.8, textColor=INK,
))
styles.add(ParagraphStyle(
    name="TableCellBold", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.65, leading=9.8, textColor=INK,
))
styles.add(ParagraphStyle(
    name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=10.1, leading=14, textColor=NAVY, alignment=TA_LEFT,
))
styles.add(ParagraphStyle(
    name="Diagram", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=8.3, leading=10.4, textColor=NAVY, alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="Reference", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.35,
    leading=11.5, textColor=INK, leftIndent=10, firstLineIndent=-10, spaceAfter=5,
))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, 1.1 * cm, PAGE_W - MARGIN_X, 1.1 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN_X, 0.68 * cm, "Synthetic Image Generation - Second Review Report")
    canvas.drawRightString(PAGE_W - MARGIN_X, 0.68 * cm, f"Page {doc.page}")
    canvas.restoreState()


def title(text):
    return p(text, styles["Section"])


def section_rule():
    t = Table([["" ]], colWidths=[CONTENT_W], rowHeights=[1])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL)]))
    return t


def info_table(rows, widths, header=True):
    rendered = []
    for ri, row in enumerate(rows):
        rendered.append([
            p(cell, styles["TableHead"] if header and ri == 0 else styles["TableCell"])
            for cell in row
        ])
    table = Table(rendered, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ]
    if len(rows) > 2:
        commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE_BLUE]))
    table.setStyle(TableStyle(commands))
    return table


def box(text, accent=TEAL):
    table = Table([[p(text, styles["Callout"])]], colWidths=[CONTENT_W])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE_TEAL),
        ("BOX", (0, 0), (-1, -1), 0.7, accent),
        ("LINEBEFORE", (0, 0), (0, -1), 4, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    return table


def diagram_box(label, color=PALE_BLUE):
    table = Table([[p(label, styles["Diagram"])]], colWidths=[2.25 * cm], rowHeights=[1.15 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), color),
        ("BOX", (0, 0), (-1, -1), 0.55, BLUE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def arrow():
    return p("<font color='#2A9D8F' size='14'><b>&gt;</b></font>", styles["Diagram"])


def fit_image(path, width, max_height):
    image = Image(str(path))
    scale = min(width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    return image


story = []

# Cover
story += [Spacer(1, 2.0 * cm), p("PROJECT REVIEW DOCUMENT", styles["CoverKicker"])]
story += [p("Synthetic Image Generation", styles["CoverTitle"])]
story += [p("Second Review: model architecture, code walkthrough, output analysis, and literature context", styles["CoverSub"])]
story += [Spacer(1, 0.7 * cm), section_rule(), Spacer(1, 0.7 * cm)]
cover_rows = [
    [p("<b>Current demonstrator</b>", styles["Body"]), p("Class-conditional variational autoencoder (CVAE) that generates 32 x 32 RGB CIFAR-10-style images.", styles["Body"])],
    [p("<b>Primary evidence</b>", styles["Body"]), p("20-epoch CVAE training run, reconstruction/sample figures, and an earlier VAE downstream comparison.", styles["Body"])],
    [p("<b>Review message</b>", styles["Body"]), p("A functioning, explainable baseline: class-aware generation is demonstrated, while resolution, data scale, and evaluation remain clear next-step limits.", styles["Body"])],
]
cover_table = Table(cover_rows, colWidths=[4.0 * cm, CONTENT_W - 4.0 * cm])
cover_table.setStyle(TableStyle([
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("BACKGROUND", (0, 0), (0, -1), PALE_BLUE),
    ("BOX", (0, 0), (-1, -1), 0.6, LINE),
    ("INNERGRID", (0, 0), (-1, -1), 0.35, LINE),
    ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ("TOPPADDING", (0, 0), (-1, -1), 8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
]))
story += [cover_table, Spacer(1, 1.15 * cm)]
story += [box("<b>Presentation line:</b> “This project is a CVAE-based synthetic-image baseline. It learns a compact distribution of CIFAR-10 images and uses the requested class label in both encoding and decoding so the user can generate a selected category.”")]
story += [Spacer(1, 1.25 * cm), p("Prepared from the implemented codebase and recorded experiment artifacts", styles["CoverSub"])]
story += [PageBreak()]

# Page 2: overview and architecture
story += [title("1. System overview"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("The repository contains an earlier unconditional VAE (V1) and the current interactive CVAE (V2). The web demonstrator loads the V2 checkpoint and produces a new image after the user chooses one of the ten CIFAR-10 classes.", styles["Body"])]
story += [info_table([
    ["Version", "Purpose", "Core settings", "Current role"],
    ["V1 VAE", "Initial reconstruction and augmentation baseline", "latent 48; 15 epochs; 2,500-image subset", "Retained for baseline metrics"],
    ["V2 CVAE", "Class-selected synthetic image generator", "latent 128; label embedding 32; 20 epochs; 5,000-image subset", "Model used by the UI/API"],
], [2.0*cm, 4.2*cm, 5.2*cm, CONTENT_W - 11.4*cm])]
story += [Spacer(1, 0.28 * cm), p("<b>End-to-end interaction:</b> React/Vite UI -> FastAPI <font face='Courier'>/api/generate</font> -> PyTorch CVAE checkpoint -> PNG converted to a base64 data URL -> image shown in a modal on the same page.", styles["Body"])]
story += [p("<b>Important distinction:</b> the generator is not retrieving a stored image. It samples a new latent vector <i>z</i> from a normal distribution and decodes it together with the selected class label.", styles["Body"])]
story += [Spacer(1, 0.1 * cm), title("2. Current CVAE architecture"), section_rule(), Spacer(1, 0.25 * cm)]
story += [p("The design follows the variational autoencoder framework of Kingma and Welling [1], extended with class conditioning as in the CVAE formulation of Sohn, Lee, and Yan [2]. Conditioning is applied at both sides of the model, rather than only at output time.", styles["Body"])]

flow = Table([[diagram_box("Input image<br/>3 x 32 x 32"), arrow(), diagram_box("Encoder<br/>64 -> 128 -> 256 channels"), arrow(), diagram_box("Posterior heads<br/>mu, log variance<br/>128 each", PALE_TEAL), arrow(), diagram_box("Sample z<br/>128 values", PALE_TEAL)]], colWidths=[2.25*cm, 0.6*cm, 2.25*cm, 0.6*cm, 2.25*cm, 0.6*cm, 2.25*cm])
flow.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
story += [flow, Spacer(1, 0.14 * cm)]
flow2 = Table([[diagram_box("Class y<br/>0...9", PALE_TEAL), arrow(), diagram_box("Embedding<br/>32 values", PALE_TEAL), arrow(), diagram_box("Join [z; embedding]<br/>160 values"), arrow(), diagram_box("Decoder<br/>256 -> 128 -> 64 -> RGB", PALE_BLUE)]], colWidths=[2.25*cm, 0.6*cm, 2.25*cm, 0.6*cm, 2.25*cm, 0.6*cm, 2.25*cm])
flow2.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
story += [flow2, Spacer(1, 0.25 * cm)]
story += [info_table([
    ["Stage", "Implemented layers and dimensions", "Why it is there"],
    ["Encoder", "Conv2d 3->64->128->256, kernel 4, stride 2; BatchNorm + LeakyReLU; output 256 x 4 x 4", "Compresses spatial content while preserving useful visual features."],
    ["Conditioning", "Embedding(10, 32); concatenated with flattened encoder features and later with z", "Makes the latent posterior and the decoded image depend on the requested class."],
    ["Latent model", "Two linear heads produce mu and logvar, each length 128", "Represents a distribution rather than one fixed code."],
    ["Decoder", "Linear to 256 x 4 x 4; transposed convolutions 256->128->64->3; sigmoid output", "Upsamples a sampled latent code back to normalized RGB pixels."],
], [2.3*cm, 8.0*cm, CONTENT_W - 10.3*cm])]
story += [PageBreak()]

# Page 3: learning + code
story += [title("3. How learning works"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("For every training pair (image <i>x</i>, class <i>y</i>), the encoder produces a mean and log-variance. The reparameterization step draws <i>z = mu + sigma x epsilon</i>, where epsilon is random normal noise. This keeps sampling differentiable during training [1].", styles["Body"])]
story += [box("<b>Training objective:</b> Total loss = reconstruction loss + KL divergence. The implementation uses summed mean-squared error (MSE) for reconstruction and the standard closed-form KL term to keep the posterior near N(0, I).")]
story += [Spacer(1, 0.2 * cm)]
story += [info_table([
    ["Term", "What the code measures", "Interpretation"],
    ["Reconstruction loss", "<font face='Courier'>mse_loss(reconstruction, x, reduction='sum')</font>", "Pixelwise difference between input and reconstruction. Lower means closer reconstruction."],
    ["KL loss", "<font face='Courier'>-0.5 * sum(1 + logvar - mu^2 - exp(logvar))</font>", "Regularizes individual image encodings toward the unit normal prior."],
    ["Sampling", "<font face='Courier'>z = mu + exp(0.5*logvar) * randn_like(std)</font>", "Lets gradients train mu/logvar while retaining variation."],
], [3.0*cm, 7.4*cm, CONTENT_W - 10.4*cm])]
story += [Spacer(1, 0.26 * cm), p("<b>Why the label enters twice:</b> The encoder needs the class to learn a class-aware posterior, and the decoder needs the class to turn a random z into the selected category. During pure generation, only the decoder path is used: random z plus the user-selected y produces an image.", styles["Body"])]
story += [Spacer(1, 0.1 * cm), title("4. Code explanation: file map"), section_rule(), Spacer(1, 0.22 * cm)]
story += [info_table([
    ["File", "Responsibility", "Key explanation for review"],
    ["config.py", "Single source for dimensions, classes, paths, and training settings.", "V2 uses 5,000 images, 20 epochs, latent dimension 128, and embedding dimension 32."],
    ["models/cvae.py", "Defines encoder, label embedding, posterior heads, sampling, and decoder.", "<font face='Courier'>encode</font> returns mu/logvar; <font face='Courier'>reparameterize</font> samples z; <font face='Courier'>decode</font> rebuilds the image."],
    ["scripts/train_cvae.py", "Loads CIFAR-10, trains the CVAE with Adam, saves metrics/checkpoint.", "Loss values are divided by dataset size before being logged, enabling epoch-to-epoch comparison."],
    ["scripts/generate_by_class.py", "Produces class-organized sample grids and reconstructions.", "Used to create evidence figures for visual assessment."],
    ["api/server.py", "Loads the checkpoint once and exposes the generation endpoint.", "Converts the tensor output into PNG data for the browser."],
    ["frontend/src/App.tsx", "Minimal class selector and Generate button.", "POSTs a class id, then shows the returned image in a popup modal."],
], [3.0*cm, 6.15*cm, CONTENT_W - 9.15*cm])]
story += [Spacer(1, 0.2 * cm)]
story += [box("<b>One-click demo flow:</b> User selects “truck” -> frontend sends class_name=\"truck\" -> API maps it to CIFAR-10 index 9, samples z -> CVAE decodes (z, truck embedding) -> API returns a PNG -> modal displays the generated truck.", BLUE)]
story += [PageBreak()]

# Detailed code explanation
story += [title("5. Detailed code walkthrough: model and training"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("This walkthrough explains the code in execution order. It is useful when the reviewer asks what a particular function does and why it is necessary.", styles["Body"])]
story += [p("<b>A. Model initialization - <font face='Courier'>CVAE.__init__</font></b>. The constructor first stores the hyperparameters and creates <font face='Courier'>nn.Embedding(10, 32)</font>. Every integer class id (0 to 9) becomes a learnable 32-number vector. The convolutional encoder compresses the image to 256 x 4 x 4, which is flattened to 4,096 values. Concatenating the 32-value class embedding makes a 4,128-value input to the two posterior heads.", styles["Body"])]
story += [info_table([
    ["Function", "Input", "What happens inside", "Output / why it matters"],
    ["encode(x, y)", "Image batch x and integer labels y", "Runs x through the convolutional encoder; gets embedding(y); concatenates both tensors.", "Two vectors: mu and logvar. They define one normal distribution per input image."],
    ["reparameterize(mu, logvar)", "Posterior parameters", "Computes std = exp(0.5 * logvar), draws standard normal eps, returns mu + eps * std.", "A stochastic latent z while preserving a differentiable path for learning [1]."],
    ["decode(z, y)", "Latent z and label y", "Embeds y again, joins [z; embedding], maps through a linear layer, then three transposed-convolution blocks.", "A 3 x 32 x 32 RGB tensor. This is the actual generator path used by the API."],
    ["forward(x, y)", "Training image and label", "Calls encode, reparameterize, then decode in sequence.", "Reconstruction plus mu/logvar, needed to calculate both loss terms."],
], [3.0*cm, 3.25*cm, 6.25*cm, CONTENT_W - 12.5*cm])]
story += [Spacer(1, 0.18 * cm)]
story += [box("<b>Shape trace for one training example:</b> x [3,32,32] -> encoder [256,4,4] -> flatten [4096] + label embedding [32] -> mu/logvar [128] -> sampled z [128] + label embedding [32] -> decoder -> reconstruction [3,32,32].")]
story += [Spacer(1, 0.2 * cm)]
story += [p("<b>B. Training loop - <font face='Courier'>scripts/train_cvae.py</font></b>. The script fixes the random seed, loads CIFAR-10, selects the configured 5,000-image subset, shuffles mini-batches of 64, and chooses GPU when available. Each batch follows the same four operations: <font face='Courier'>optimizer.zero_grad()</font>, model forward pass, loss calculation plus <font face='Courier'>loss.backward()</font>, then <font face='Courier'>optimizer.step()</font>. Adam updates the learnable weights after every batch.", styles["Body"])]
story += [p("The script accumulates total/reconstruction/KL values across all mini-batches, divides by the number of images for a comparable per-image epoch value, writes <font face='Courier'>results/cvae_metrics.csv</font>, and saves a checkpoint at epoch 10 and at the final epoch. The checkpoint contains the parameter state plus latent/class/embedding settings, allowing the API to rebuild the correct architecture later.", styles["Body"])]
story += [PageBreak()]

story += [title("6. Detailed code walkthrough: API and React UI"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("<b>A. API - <font face='Courier'>api/server.py</font></b>. FastAPI provides a small HTTP layer between the browser and PyTorch. The endpoint accepts a JSON object such as <font face='Courier'>{\"class_name\": \"truck\"}</font> and returns the normalized class name plus a PNG data URL.", styles["Body"])]
story += [info_table([
    ["Code part", "Explanation", "Why it is important"],
    ["GenerateRequest / GenerateResponse", "Pydantic models define the allowed request and response fields.", "Makes the API contract explicit and avoids ad-hoc payload handling."],
    ["get_model()", "Loads cvae.pt only on the first request, restores the saved weights, puts the model on CPU/GPU, then calls eval().", "The global cached model avoids costly checkpoint loading for every click. eval() fixes inference behavior."],
    ["generate_image(request)", "Lowercases and validates the class, converts it to the CIFAR-10 index, samples random z, then calls model.decode(z, labels) inside no_grad().", "no_grad() prevents gradient storage, making a generation request faster and lighter."],
    ["tensor_to_data_url(image)", "Clamps pixels to [0,1], changes tensor layout from CHW to HWC, converts to uint8 PNG bytes, then Base64 encodes them.", "Browsers can render the returned data URL directly without a separate image-file endpoint."],
    ["serve_demo()", "Returns the built Vite index.html and mounts its assets when the dist folder exists.", "Lets the frontend and API run together from port 8000 after a production build."],
], [3.4*cm, 8.1*cm, CONTENT_W - 11.5*cm])]
story += [Spacer(1, 0.2 * cm)]
story += [p("<b>B. Frontend - <font face='Courier'>frontend/src/App.tsx</font></b>. React state is deliberately small: <font face='Courier'>selectedClass</font> stores the dropdown choice; <font face='Courier'>image</font> stores the API result or null; <font face='Courier'>loading</font> disables repeated requests; and <font face='Courier'>error</font> stores a friendly failure message.", styles["Body"])]
story += [info_table([
    ["UI step", "What generateImage() does"],
    ["1. Start", "Sets loading=true and clears an old error so the button shows “Generating”."],
    ["2. Request", "Uses fetch() to POST the selected class as JSON to /api/generate."],
    ["3. Success", "Stores the returned class_name and image_data_url in state; React then renders the modal automatically."],
    ["4. Failure", "Reads the API error message when possible and shows it with role=alert."],
    ["5. Close / retry", "The close button clears image state. “Generate another” calls the same function, so it samples a fresh z."],
], [3.2*cm, CONTENT_W - 3.2*cm])]
story += [Spacer(1, 0.18 * cm)]
story += [box("<b>Best way to explain the UI:</b> React does not perform AI inference. It collects the requested class and displays the API response. PyTorch on the server owns the actual CVAE sampling and decoding.", BLUE)]
story += [PageBreak()]

# Page 4 Results
story += [title("7. Output analysis: what the experiment shows"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("The recorded values support that the model learned a useful low-resolution distribution. This is a prototype result, not a competitive image-generation benchmark: the CVAE was trained on a 5,000-image subset of CIFAR-10, whose original training set contains 50,000 32 x 32 images [3].", styles["Body"])]
story += [info_table([
    ["CVAE measure", "Epoch 1", "Epoch 20", "Reading"],
    ["Total loss / image", "142.46", "78.76", "45% decrease during training"],
    ["Reconstruction loss / image", "120.49", "57.90", "Main driver of the improvement"],
    ["KL loss / image", "21.97", "20.85", "Stayed near 21; latent regularization remained active"],
    ["Time / epoch", "21.1 sec", "19.7 sec", "Stable training duration in this run"],
], [4.3*cm, 2.25*cm, 2.25*cm, CONTENT_W - 8.8*cm])]
story += [Spacer(1, 0.25 * cm)]
story += [p("<b>Visual finding:</b> Samples show coarse class cues such as the horizontal shape of airplanes/ships, vehicle-like bodies for automobiles and trucks, and broad color/composition. Fine texture, object boundaries, and animal detail remain soft. The reconstructions retain overall color and layout, but lose high-frequency detail.", styles["Body"])]
story += [fit_image(SAMPLES, CONTENT_W, 8.2 * cm), Spacer(1, 0.08*cm)]
story += [p("Figure 1. CVAE samples arranged by requested CIFAR-10 class. Each cell is newly sampled from z with the class embedding supplied to the decoder.", styles["Small"])]
story += [PageBreak()]

# Page 5 Results and V1 metric
story += [title("8. Reconstruction evidence and baseline comparison"), section_rule(), Spacer(1, 0.22 * cm)]
story += [fit_image(RECONSTRUCTIONS, CONTENT_W, 8.0 * cm), Spacer(1, 0.08*cm)]
story += [p("Figure 2. Reconstruction pairs from the CVAE. The model reproduces broad visual structure but not sharp, exact details. This is expected for a compact, MSE-trained 32 x 32 baseline and must be reported as a limitation rather than hidden.", styles["Small"])]
story += [Spacer(1, 0.18 * cm)]
story += [p("The earlier V1 experiment gives a separate, limited downstream signal. Its reconstruction MSE was 0.02089. A small CNN trained on real data scored 18.85% accuracy; adding 1,000 VAE reconstructions raised it to 20.50% on the project test setup. The absolute gain is 1.65 percentage points, but the classifier, training split, and evaluation are small; this is an exploratory observation, not proof that synthetic data improves classification generally.", styles["Body"])]
story += [info_table([
    ["V1 CNN run", "Training size", "Accuracy", "Macro F1", "Interpretation"],
    ["Real only", "1,750", "18.85%", "0.1246", "Baseline classifier"],
    ["Real + VAE reconstructions", "2,750", "20.50%", "0.1397", "Small improvement in this controlled project run"],
], [3.6*cm, 2.65*cm, 2.2*cm, 2.2*cm, CONTENT_W - 10.65*cm])]
story += [Spacer(1, 0.22 * cm), box("<b>Defensible conclusion:</b> The current project demonstrates conditional sampling and learning progress. It does not yet demonstrate photorealistic quality, broad diversity measurement, or state-of-the-art performance.")]
story += [PageBreak()]

# Page 6 Literature
story += [title("9. Positioning the work against past literature"), section_rule(), Spacer(1, 0.22 * cm)]
story += [p("The correct comparison is conceptual and methodological, not a claim that this student prototype matches large-scale published systems. These papers explain why the architecture and evaluation choices are appropriate.", styles["Body"])]
story += [info_table([
    ["Literature", "Relevant idea", "How this project relates"],
    ["Kingma & Welling (2014) [1]", "Variational autoencoders optimize an evidence lower bound using an inference network and reparameterized latent sampling.", "The project implements mu/logvar, normal sampling, reconstruction plus KL loss, and a convolutional encoder/decoder."],
    ["Sohn, Lee & Yan (2015) [2]", "Conditional VAEs include side information to steer the generation process.", "The project embeds the CIFAR-10 label and concatenates it in both encoder and decoder paths."],
    ["Krizhevsky (2009) [3]", "CIFAR-10 is a 10-class, 32 x 32 RGB natural-image dataset with 50,000 training and 10,000 test images.", "The project uses the native 32 x 32 format but trains the CVAE on 5,000 images, so reduced visual quality is expected."],
    ["Heusel et al. (2017) [4]", "FID compares generated and real image feature distributions and is widely used alongside qualitative inspection.", "FID was not computed here; it is a clear next evaluation step once a larger held-out generation set is available."],
], [3.55*cm, 6.1*cm, CONTENT_W - 9.65*cm])]
story += [Spacer(1, 0.25 * cm)]
story += [p("<b>Why samples are blurry:</b> The visible softness is consistent with the trade-off of a small VAE trained at 32 x 32 with pixelwise MSE. The model is rewarded for average pixel similarity, while detailed multimodal structures such as fur, wheels, and edges are harder to preserve. The smaller-than-standard data subset further limits coverage of within-class variation.", styles["Body"])]
story += [p("<b>Fair next steps:</b> train on all 50,000 CIFAR-10 training images for longer; report FID [4] and class-wise statistics; compare with a CNN classifier trained on truly sampled CVAE images (not only reconstructions); then consider a perceptual/adversarial objective or a higher-capacity conditional generator if improved sharpness is required.", styles["Body"])]
story += [Spacer(1, 0.12 * cm), title("10. Questions you can answer in the review"), section_rule(), Spacer(1, 0.2 * cm)]
qa_rows = [
    ["Question", "Concise answer"],
    ["Why use a CVAE?", "It is a controllable generative model: the class label lets the user ask for a particular category rather than an uncontrolled random image."],
    ["How is it different from a classifier?", "A classifier predicts a label for an input. This CVAE learns a distribution and creates an image from random latent noise plus a label."],
    ["Is the output real?", "No. It is a new synthetic 32 x 32 image. It should resemble the requested class statistically, not copy a training image."],
    ["What is the main limitation?", "Image sharpness and coverage are limited by the MSE objective, 32 x 32 resolution, 5,000-image subset, and brief training run."],
]
story += [info_table(qa_rows, [4.0*cm, CONTENT_W - 4.0*cm])]
story += [PageBreak()]

# References
story += [title("References and evidence sources"), section_rule(), Spacer(1, 0.25 * cm)]
refs = [
    "[1] D. P. Kingma and M. Welling, <i>Auto-Encoding Variational Bayes</i>, 2014. arXiv:1312.6114. https://arxiv.org/abs/1312.6114",
    "[2] K. Sohn, H. Lee, and X. Yan, <i>Learning Structured Output Representation using Deep Conditional Generative Models</i>, NeurIPS 2015. https://proceedings.neurips.cc/paper_files/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf",
    "[3] A. Krizhevsky, <i>Learning Multiple Layers of Features from Tiny Images</i>, 2009. CIFAR-10 technical report. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf",
    "[4] M. Heusel et al., <i>GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium</i>, 2017. arXiv:1706.08500. https://arxiv.org/abs/1706.08500",
]
for reference in refs:
    story.append(p(reference, styles["Reference"]))
story += [Spacer(1, 0.25 * cm), title("Project artifacts used in this report"), section_rule(), Spacer(1, 0.18 * cm)]
artifact_rows = [
    ["Artifact", "Evidence used"],
    ["models/cvae.py", "Architecture dimensions, label embedding, encoder/decoder, reparameterization."],
    ["scripts/train_cvae.py and config.py", "Training objective, optimizer, batch/data/latent settings, epoch count."],
    ["results/cvae_metrics.csv", "Per-image loss values from epochs 1 to 20."],
    ["results/figures/cvae_samples_by_class.png", "Qualitative, class-organized generation evidence."],
    ["results/figures/cvae_reconstructions.png", "Qualitative reconstruction evidence."],
    ["results/metrics.csv and results/cnn_comparison.csv", "V1 reconstruction MSE and exploratory CNN comparison."],
]
story += [info_table(artifact_rows, [6.7*cm, CONTENT_W - 6.7*cm])]
story += [Spacer(1, 0.3 * cm), box("<b>Final review summary:</b> The project is technically coherent: the CVAE architecture matches the conditional-variational principle, the code separates model/training/API/UI responsibilities, and the reported results are interpreted with both evidence and limitations.")]


OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc = BaseDocTemplate(
    str(OUTPUT), pagesize=A4,
    leftMargin=MARGIN_X, rightMargin=MARGIN_X,
    topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
)
frame = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_W, PAGE_H - MARGIN_TOP - MARGIN_BOTTOM, id="main")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=footer)])
doc.build(story)
print(OUTPUT)
