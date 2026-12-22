// ==================================================
// 1. GLOBAL VARIABLES
// ==================================================

let currentFile = null;
let processedImage = null;
let predictionData = null;
let datasetSamples = [];
let busy = false;

const $ = (id) => document.getElementById(id);


// ==================================================
// 2. STATUS MESSAGES
// ==================================================

function setStatus(message, type = "") {
    $("statusMessage").textContent = message;
    $("statusMessage").className = `status ${type}`;
}

function setBusy(value) {
    busy = value;

    [
        "processBtn",
        "featureBtn",
        "predictBtn",
        "loadSample",
        "resetBtn",
        "imageInput",
        "sampleSelect",
        "operation"
    ].forEach(id => {
        $(id).disabled = value;
    });
}


// ==================================================
// 3. API COMMUNICATION
// ==================================================

async function callAPI(endpoint, parameters = {}) {

    if (!currentFile) {
        throw new Error("Please upload an image first.");
    }

    const formData = new FormData();

    formData.append("image", currentFile);

    Object.entries(parameters).forEach(([key, value]) => {
        formData.append(key, value);
    });

    const response = await fetch(endpoint, {
        method: "POST",
        body: formData
    });

    if (response.status === 413) {
        throw new Error("Image exceeds the upload size limit.");
    }

    const data = await response.json();

    if (!response.ok || !data.success) {
        throw new Error(data.error || "Processing failed.");
    }

    return data;
}


// ==================================================
// 4. DISPLAY IMAGES
// ==================================================

function showImages(original, processed) {

    $("originalImage").src = original;
    $("originalImage").hidden = false;
    $("originalPlaceholder").hidden = true;

    $("processedImage").src = processed;
    $("processedImage").hidden = false;
    $("processedPlaceholder").hidden = true;

    processedImage = processed;

    $("downloadImage").disabled = false;
}


// ==================================================
// 5. DISPLAY METRICS
// ==================================================

function displayMetrics(containerId, metrics) {

    const container = $(containerId);

    container.replaceChildren();

    Object.entries(metrics).forEach(([key, value]) => {

        const card = document.createElement("div");
        card.className = "metric-card";

        const label = document.createElement("span");
        label.textContent = key;

        const result = document.createElement("strong");
        result.textContent = value;

        card.append(label, result);
        container.appendChild(card);
    });
}


// ==================================================
// 6. HISTOGRAM VISUALIZATION
// ==================================================

function plotHistogram(original, processed) {

    if (typeof Plotly === "undefined") {
        $("histogramChart").textContent =
            "Chart library unavailable. Check internet connection.";
        return;
    }

    const intensities = Array.from(
        { length: 256 }, (_, i) => i
    );

    const traces = [
        {
            x: intensities,
            y: original,
            type: "scatter",
            mode: "lines",
            name: "Original",
            line: {
                color: "#94a3b8",
                width: 2
            }
        },
        {
            x: intensities,
            y: processed,
            type: "scatter",
            mode: "lines",
            name: "Processed",
            line: {
                color: "#38bdf8",
                width: 2
            }
        }
    ];

    const layout = {
        paper_bgcolor: "#111c2e",
        plot_bgcolor: "#111c2e",
        font: { color: "#cbd5e1" },
        margin: { l: 60, r: 20, t: 25, b: 50 },

        xaxis: {
            title: "Pixel Intensity",
            range: [0, 255],
            gridcolor: "#26364c"
        },

        yaxis: {
            title: "Frequency",
            gridcolor: "#26364c"
        },

        legend: {
            orientation: "h"
        },

        height: 320
    };

    Plotly.react(
        "histogramChart",
        traces,
        layout,
        { responsive: true, displaylogo: false }
    );
}


// ==================================================
// 7. CLEAR PREVIOUS ANALYSIS
// ==================================================

function clearAnalysis() {

    predictionData = null;

    $("featureSummary").replaceChildren();
    $("predictionMetrics").replaceChildren();

    $("featureTable").innerHTML =
        '<tr><td colspan="3">Extract features to view results.</td></tr>';

    $("predictionResult").textContent =
        "Awaiting prediction";

    $("predictionDetails").textContent = "";

    $("downloadResults").disabled = true;

    $("metricsGrid").textContent =
        "Apply an algorithm to view its metrics.";
}


// ==================================================
// 8. IMAGE UPLOAD
// ==================================================

async function uploadImage(file) {

    if (!file || busy) return;

    if (!/\.(jpg|jpeg|png)$/i.test(file.name)) {
        setStatus("Only JPG, JPEG and PNG are supported.", "error");
        return;
    }

    if (file.size >= 5 * 1024 * 1024) {
        setStatus("Image must be smaller than 5 MB.", "error");
        return;
    }

    currentFile = file;

    clearAnalysis();

    processedImage = null;
    $("downloadImage").disabled = true;

    $("originalImage").hidden = true;
    $("processedImage").hidden = true;
    $("originalPlaceholder").hidden = false;
    $("processedPlaceholder").hidden = false;

    $("metadataGrid").replaceChildren();

    setBusy(true);
    setStatus("Uploading and validating image...", "loading");

    try {

        const data = await callAPI("/api/upload");

        $("fileName").textContent = file.name;

        showImages(data.original, data.processed);

        displayMetrics("metadataGrid", data.metadata);

        plotHistogram(data.histogram, data.histogram);

        $("operationBadge").textContent = "Image Acquired";

        setStatus(
            "Image uploaded and validated successfully.",
            "success"
        );

    } catch (error) {

        currentFile = null;
        $("fileName").textContent = "No valid image selected";

        setStatus(error.message, "error");

    } finally {

        setBusy(false);
    }
}


// ==================================================
// 9. FILE INPUT AND DRAG-AND-DROP
// ==================================================

$("imageInput").addEventListener("change", event => {

    const file = event.target.files[0];

    uploadImage(file);
});

const dropZone = $("dropZone");

dropZone.addEventListener("dragover", event => {

    event.preventDefault();

    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {

    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", event => {

    event.preventDefault();

    dropZone.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    uploadImage(file);
});


// ==================================================
// 10. ADJUSTABLE PROCESSING PARAMETERS
// ==================================================

function updateControls() {

    const operation = $("operation").value;

    $("kernelControl").hidden = ![
        "gaussian",
        "median",
        "erosion",
        "dilation",
        "opening",
        "closing"
    ].includes(operation);

    $("radiusControl").hidden = ![
        "lpf", "hpf"
    ].includes(operation);

    $("qualityControl").hidden =
        operation !== "compression";

    $("cannyControl").hidden =
        operation !== "canny";
}

$("operation").addEventListener(
    "change", updateControls
);

["radius", "quality", "low", "high"].forEach(id => {

    $(id).addEventListener("input", () => {

        $(id + "Value").textContent = $(id).value;
    });
});


// ==================================================
// 11. APPLY IMAGE PROCESSING
// ==================================================

$("processBtn").addEventListener("click", async () => {

    if (busy) return;

    if (!currentFile) {
        setStatus("Please upload an image first.", "error");
        return;
    }

    const operation = $("operation").value;

    const operationName =
        $("operation").selectedOptions[0].textContent.trim();

    if (
        operation === "canny" &&
        Number($("low").value) >= Number($("high").value)
    ) {
        setStatus(
            "Lower threshold must be below upper threshold.",
            "error"
        );
        return;
    }

    setBusy(true);

    setStatus(
        `Applying ${operationName}...`,
        "loading"
    );

    try {

        const data = await callAPI("/api/process", {
            operation: operation,
            kernel_size: $("kernelSize").value,
            radius: $("radius").value,
            quality: $("quality").value,

            low: operation === "canny"
                ? $("low").value : 50,

            high: operation === "canny"
                ? $("high").value : 150
        });

        showImages(data.original, data.processed);

        plotHistogram(
            data.original_histogram,
            data.processed_histogram
        );

        displayMetrics("metricsGrid", data.metrics);

        $("operationBadge").textContent = operationName;

        setStatus(
            `${operationName} completed successfully.`,
            "success"
        );

    } catch (error) {

        setStatus(error.message, "error");

    } finally {

        setBusy(false);
    }
});


// ==================================================
// 12. FEATURE EXTRACTION TABLE
// ==================================================

function displayFeatures(features) {

    const table = $("featureTable");

    table.replaceChildren();

    const shapeFeatures = [
        "Area",
        "Perimeter",
        "Aspect Ratio",
        "Circularity",
        "Extent"
    ];

    Object.entries(features).forEach(([name, value]) => {

        let category;

        if (shapeFeatures.includes(name)) {
            category = "Shape";
        } else if (name.startsWith("Hu_")) {
            category = "Hu Moments";
        } else {
            category = "GLCM Texture";
        }

        const row = document.createElement("tr");

        [
            category,
            name,
            Number(value).toFixed(6)
        ].forEach(item => {

            const cell = document.createElement("td");

            cell.textContent = item;

            row.appendChild(cell);
        });

        table.appendChild(row);
    });
}


// ==================================================
// 13. FEATURE EXTRACTION API
// ==================================================

$("featureBtn").addEventListener("click", async () => {

    if (busy) return;

    if (!currentFile) {
        setStatus("Please upload an image first.", "error");
        return;
    }

    setBusy(true);

    setStatus("Extracting image features...", "loading");

    try {

        const data = await callAPI("/api/features");

        displayFeatures(data.features);

        displayMetrics("featureSummary", {
            "Total Features": data.feature_count,
            "Shape Features": 5,
            "Hu Moments": 7,
            "GLCM Features": 6,
            "Extraction Time (ms)": data.processing_time
        });

        setStatus(
            "All 18 image features extracted successfully.",
            "success"
        );

        $("featureSection").scrollIntoView({
            behavior: "smooth"
        });

    } catch (error) {

        setStatus(error.message, "error");

    } finally {

        setBusy(false);
    }
});


// ==================================================
// 14. AI CAR MODEL RECOGNITION
// ==================================================

$("predictBtn").addEventListener("click", async () => {

    if (busy) return;

    if (!currentFile) {
        setStatus("Please upload an image first.", "error");
        return;
    }

    setBusy(true);

    setStatus(
        "Analyzing taillight and recognizing car model...",
        "loading"
    );

    try {

        const data = await callAPI("/api/predict");

        predictionData = data;

        $("predictionResult").textContent =
            data.prediction;

        $("predictionDetails").textContent =
            `${data.classifier} | ${data.warning}`;

        displayMetrics("predictionMetrics", {
            "Classifier": data.classifier,
            "Features Used": data.feature_count,
            "Feature Time (ms)": data.feature_time,
            "Prediction Time (ms)": data.prediction_time
        });

        displayFeatures(data.features);

        displayMetrics("featureSummary", {
            "Total Features": data.feature_count,
            "Shape Features": 5,
            "Hu Moments": 7,
            "GLCM Features": 6,
            "Extraction Time (ms)": data.feature_time
        });

        $("downloadResults").disabled = false;

        setStatus(
            "Car model recognition completed.",
            "success"
        );

        $("predictionSection").scrollIntoView({
            behavior: "smooth"
        });

    } catch (error) {

        setStatus(error.message, "error");

    } finally {

        setBusy(false);
    }
});


// ==================================================
// 15. DOWNLOAD PROCESSED IMAGE
// ==================================================

$("downloadImage").addEventListener("click", () => {

    if (!processedImage) return;

    const link = document.createElement("a");

    link.href = processedImage;

    link.download = "taillight_processed.png";

    link.click();
});


// ==================================================
// 16. DOWNLOAD ANALYSIS RESULTS
// ==================================================

function escapeCSV(value) {

    let text = String(value);

    // Prevent spreadsheet formula interpretation
    if (/^[=+@\t\r]/.test(text)) {
        text = "'" + text;
    }

    return '"' + text.replace(/"/g, '""') + '"';
}

$("downloadResults").addEventListener("click", () => {

    if (!predictionData || !currentFile) return;

    const rows = [
        ["Image Name", currentFile.name],
        ["Predicted Car Model", predictionData.prediction],
        ["Classifier", predictionData.classifier],
        ["Feature Count", predictionData.feature_count],
        ["Feature Time (ms)", predictionData.feature_time],
        ["Prediction Time (ms)", predictionData.prediction_time],
        [],
        ["Feature", "Value"],
        ...Object.entries(predictionData.features)
    ];

    const csv = rows.map(row =>
        row.map(escapeCSV).join(",")
    ).join("\n");

    const blob = new Blob([csv], {
        type: "text/csv;charset=utf-8;"
    });

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "taillight_analysis.csv";

    link.click();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
});


// ==================================================
// 17. DATASET SAMPLE EXPLORER
// ==================================================

async function loadDatasetSamples() {

    try {

        const response = await fetch("/api/samples");

        if (!response.ok) {
            throw new Error("Could not load samples.");
        }

        datasetSamples = await response.json();

        const select = $("sampleSelect");

        select.innerHTML =
            '<option value="">Select sample image</option>';

        datasetSamples.forEach((sample, index) => {

            const option = document.createElement("option");

            option.value = index;
            option.textContent = sample.name;

            select.appendChild(option);
        });

        if (datasetSamples.length === 0) {

            select.options[0].textContent =
                "No samples available";
        }

    } catch (error) {

        console.error(error);
    }
}

$("loadSample").addEventListener("click", async () => {

    if (busy) return;

    const index = $("sampleSelect").value;

    if (index === "") {

        setStatus("Please select a dataset sample.", "error");
        return;
    }

    try {

        const sample = datasetSamples[Number(index)];

        const response = await fetch(sample.image);

        const blob = await response.blob();

        const file = new File(
            [blob],
            sample.name + ".png",
            { type: "image/png" }
        );

        await uploadImage(file);

    } catch (error) {

        setStatus(error.message, "error");
    }
});


// ==================================================
// 18. MODEL PERFORMANCE EVALUATION
// ==================================================

async function loadEvaluation() {

    try {

        const response = await fetch("/api/evaluation");

        if (!response.ok) {
            throw new Error("Could not load evaluation.");
        }

        const data = await response.json();

        const table = $("evaluationTable");

        table.replaceChildren();

        data.models.forEach(model => {

            const row = document.createElement("tr");

            [
                model.name,
                model.features,
                model.accuracy.toFixed(2),
                model.precision.toFixed(2),
                model.recall.toFixed(2),
                model.f1_score.toFixed(2),
                model.fit_time.toFixed(4)
            ].forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);
            });

            table.appendChild(row);
        });

        if (typeof Plotly === "undefined") return;

        const trace = {
            x: data.models.map(model => model.name),
            y: data.models.map(model => model.accuracy),
            type: "bar",

            marker: {
                color: [
                    "#64748b",
                    "#0284c7",
                    "#38bdf8"
                ]
            },

            text: data.models.map(
                model => model.accuracy.toFixed(2) + "%"
            ),

            textposition: "outside"
        };

        const layout = {
            paper_bgcolor: "#111c2e",
            plot_bgcolor: "#111c2e",
            font: { color: "#cbd5e1" },

            yaxis: {
                title: "Accuracy (%)",
                range: [0, 100],
                gridcolor: "#26364c"
            },

            margin: {
                l: 60,
                r: 20,
                t: 25,
                b: 80
            },

            height: 350
        };

        Plotly.react(
            "evaluationChart",
            [trace],
            layout,
            { responsive: true, displaylogo: false }
        );

    } catch (error) {

        $("evaluationChart").textContent =
            error.message;
    }
}


// ==================================================
// 19. RESET WORKSPACE
// ==================================================

$("resetBtn").addEventListener("click", () => {

    if (busy) return;

    currentFile = null;
    processedImage = null;

    clearAnalysis();

    $("imageInput").value = "";
    $("sampleSelect").value = "";
    $("operation").value = "original";

    $("fileName").textContent = "No image selected";

    $("originalImage").removeAttribute("src");
    $("processedImage").removeAttribute("src");

    $("originalImage").hidden = true;
    $("processedImage").hidden = true;

    $("originalPlaceholder").hidden = false;
    $("processedPlaceholder").hidden = false;

    $("metadataGrid").textContent =
        "Image metadata will appear here.";

    $("operationBadge").textContent = "Ready";

    $("downloadImage").disabled = true;

    if (typeof Plotly !== "undefined") {
        Plotly.purge("histogramChart");
    }

    $("histogramChart").replaceChildren();

    updateControls();

    setStatus(
        "Workspace reset. Upload an image to begin."
    );

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });
});


// ==================================================
// 20. INITIALIZE APPLICATION
// ==================================================

updateControls();

loadDatasetSamples();

loadEvaluation();