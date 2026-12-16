const uploadForm = document.getElementById("uploadForm");
const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const imagePreview = document.getElementById("imagePreview");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");

const detectButton = document.getElementById("detectButton");
const loadingMessage = document.getElementById("loadingMessage");
const errorMessage = document.getElementById("errorMessage");

const resultsSection = document.getElementById("resultsSection");
const resultImage = document.getElementById("resultImage");

const diseaseName = document.getElementById("diseaseName");
const diseaseStatus = document.getElementById("diseaseStatus");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceBar = document.getElementById("confidenceBar");

const causeText = document.getElementById("causeText");
const symptomsList = document.getElementById("symptomsList");
const treatmentList = document.getElementById("treatmentList");
const preventionList = document.getElementById("preventionList");
const disclaimerText = document.getElementById("disclaimerText");

const healthyCareCard = document.getElementById("healthyCareCard");
const healthyCareList = document.getElementById("healthyCareList");

const checkAnotherButton = document.getElementById("checkAnotherButton");

let selectedImage = null;
let previewUrl = null;

const MAX_SIZE = 10 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
];

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}

function clearError() {
    errorMessage.textContent = "";
    errorMessage.hidden = true;
}

function resetPreview() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    imagePreview.removeAttribute("src");
    imagePreview.hidden = true;
    uploadPlaceholder.hidden = false;
}

function clearPreviousResults() {
    resultsSection.hidden = true;
    confidenceBar.style.width = "0%";
}

function selectImage(file) {
    clearError();

    if (!file) {
        return;
    }

    if (!ALLOWED_TYPES.includes(file.type)) {
        showError("Please select a JPG, PNG or WEBP image.");
        imageInput.value = "";
        selectedImage = null;
        resetPreview();
        return;
    }

    if (file.size > MAX_SIZE) {
        showError("The image is too large. Please select an image under 10 MB.");
        imageInput.value = "";
        selectedImage = null;
        resetPreview();
        return;
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    selectedImage = file;
    previewUrl = URL.createObjectURL(file);

    imagePreview.src = previewUrl;
    imagePreview.hidden = false;
    uploadPlaceholder.hidden = true;

    clearPreviousResults();
}

imageInput.addEventListener("change", function () {
    selectImage(this.files[0]);
});

uploadArea.addEventListener("dragover", function (event) {
    event.preventDefault();
    uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", function () {
    uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", function (event) {
    event.preventDefault();
    uploadArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    if (!file) {
        return;
    }

    try {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        imageInput.files = transfer.files;
    } catch (error) {
        console.warn("Could not update the file input.", error);
    }

    selectImage(file);
});

function addListItems(listElement, items) {
    listElement.replaceChildren();

    if (!Array.isArray(items) || items.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No additional information available.";
        listElement.appendChild(li);
        return;
    }

    items.forEach(function (item) {
        const li = document.createElement("li");
        li.textContent = String(item);
        listElement.appendChild(li);
    });
}

function displayResult(data) {
    diseaseName.textContent = data.disease_name || "Unknown result";
    diseaseStatus.textContent = data.status || "Prediction completed";

    const score = Number(data.confidence);

    if (Number.isFinite(score)) {
        confidenceValue.textContent = `${score.toFixed(2)}%`;

        // Limit the visual bar to a 0–100 range.
        const visualScore = Math.max(0, Math.min(100, score));
        confidenceBar.style.width = `${visualScore}%`;
    } else {
        confidenceValue.textContent = "Unavailable";
        confidenceBar.style.width = "0%";
    }

    causeText.textContent = data.cause || "No information available.";

    addListItems(symptomsList, data.symptoms);
    addListItems(treatmentList, data.treatment);
    addListItems(preventionList, data.prevention);

    const healthyCare = Array.isArray(data.healthy_care)
        ? data.healthy_care
        : [];

    healthyCareCard.hidden = healthyCare.length === 0;

    if (healthyCare.length > 0) {
        addListItems(healthyCareList, healthyCare);
    }

    disclaimerText.textContent =
        data.disclaimer ||
        "This AI prediction is not a confirmed diagnosis.";

    if (previewUrl) {
        resultImage.src = previewUrl;
    }

    resultsSection.hidden = false;
    resultsSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}

uploadForm.addEventListener("submit", async function (event) {
    event.preventDefault();

    clearError();

    if (!selectedImage) {
        showError("Please select a tomato leaf image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", selectedImage);

    detectButton.disabled = true;
    detectButton.textContent = "Analyzing...";
    loadingMessage.hidden = false;
    clearPreviousResults();

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        if (!data.success) {
            throw new Error(data.error || "Could not analyze the image.");
        }

        displayResult(data);

    } catch (error) {
        showError(
            error.message ||
            "Something went wrong. Please try again."
        );
    } finally {
        detectButton.disabled = false;
        detectButton.textContent = "🌿 Detect Disease";
        loadingMessage.hidden = true;
    }
});

checkAnotherButton.addEventListener("click", function () {
    uploadForm.reset();

    selectedImage = null;

    resetPreview();
    clearError();
    clearPreviousResults();

    document.getElementById("detector").scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
});
