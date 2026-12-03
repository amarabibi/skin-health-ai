from pathlib import Path

path = Path("presentation/index.html")
html = path.read_text()

styles = """
<style>
.analytics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit,minmax(280px,1fr));
    gap: 22px;
    margin: 22px 0;
}

.chart-card {
    background: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 3px 15px #172b4510;
}

.chart-card h3 {
    color: #17375e;
    margin-bottom: 20px;
}

.chart-row {
    margin: 20px 0;
}

.chart-label {
    display: flex;
    justify-content: space-between;
    margin-bottom: 8px;
    font-size: 14px;
}

.chart-track {
    height: 15px;
    background: #e8eef3;
    border-radius: 20px;
    overflow: hidden;
}

.chart-bar {
    height: 100%;
    background: linear-gradient(90deg,#126d76,#38b9a5);
    border-radius: 20px;
}

.metric-value {
    font-size: 25px;
    font-weight: bold;
    color: #126d76;
    margin: 12px 0;
}

.chart-description {
    color: #718096;
    font-size: 12px;
    margin-top: 12px;
}

.analytics-title {
    margin-bottom: 8px;
}
</style>
"""

section = """
<section id="visual-analytics">

<h2>Visual Analytics Dashboard</h2>

<p class="note">
Graphical representation of dataset composition and
experimental model performance.
</p>

<div class="analytics-grid">

<div class="chart-card">

<h3>Dataset Distribution</h3>

<div class="chart-row">
<div class="chart-label">
<span>Acne</span><strong>370 (26.66%)</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:26.66%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Pigmentation</span><strong>914 (65.85%)</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:65.85%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Rosacea</span><strong>52 (3.75%)</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:3.75%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Perioral Dermatitis</span><strong>52 (3.75%)</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:3.75%"></div>
</div>
</div>

<p class="chart-description">
Total dataset: 1,388 images.
</p>

</div>

<div class="chart-card">

<h3>Overall Model Performance</h3>

<div class="chart-row">
<div class="chart-label">
<span>Test Accuracy</span><strong>54.07%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:54.07%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Macro F1-score</span><strong>42.07%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:42.07%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Weighted F1-score</span><strong>57.00%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:57%"></div>
</div>
</div>

<p class="chart-description">
Results from the Custom CNN test experiment.
</p>

</div>

<div class="chart-card">

<h3>Class-wise F1-score</h3>

<div class="chart-row">
<div class="chart-label">
<span>Acne</span><strong>41%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:41%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Perioral Dermatitis</span><strong>15%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:15%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Pigmentation</span><strong>67%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:67%"></div>
</div>
</div>

<div class="chart-row">
<div class="chart-label">
<span>Rosacea</span><strong>44%</strong>
</div>
<div class="chart-track">
<div class="chart-bar" style="width:44%"></div>
</div>
</div>

<p class="chart-description">
F1-scores from the held-out test set.
</p>

</div>

<div class="chart-card">

<h3>Model Experiment Summary</h3>

<div class="metric-value">340,676</div>
<p>Trainable CNN parameters</p>

<hr style="margin:15px 0">

<div class="metric-value">15</div>
<p>Training epochs</p>

<hr style="margin:15px 0">

<div class="metric-value">971</div>
<p>Training images</p>

<hr style="margin:15px 0">

<div class="metric-value">209</div>
<p>Testing images</p>

</div>

</div>
</section>
"""

if 'id="visual-analytics"' in html:
    print("Visual analytics already exists.")
else:
    html = html.replace(
        '<section id="models">',
        section + '\n<section id="models">'
    )

if ".analytics-grid" not in html:
    html = html.replace("</style>", styles + "\n</style>")

path.write_text(html)

print("Visual analytics added successfully!")
print("Dataset distribution chart: Added")
print("Model performance chart: Added")
print("Class-wise F1 chart: Added")
print("Experiment summary: Added")
