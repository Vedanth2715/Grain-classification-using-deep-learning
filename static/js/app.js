/**
 * Grain Classification System - Frontend JavaScript
 */

document.addEventListener('DOMContentLoaded', () => {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewContainer = document.getElementById('previewContainer');
    const previewImage = document.getElementById('previewImage');
    const clearBtn = document.getElementById('clearBtn');
    const predictBtn = document.getElementById('predictBtn');
    const spinner = document.getElementById('spinner');
    const resultsSection = document.getElementById('resultsSection');
    const errorBanner = document.getElementById('errorBanner');
    const historyList = document.getElementById('historyList');
    const clearHistoryBtn = document.getElementById('clearHistoryBtn');

    let selectedFile = null;

    // Upload area click
    uploadArea.addEventListener('click', () => fileInput.click());

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    // File input change
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Clear preview
    clearBtn.addEventListener('click', () => {
        selectedFile = null;
        previewContainer.style.display = 'none';
        uploadArea.style.display = 'block';
        predictBtn.disabled = true;
        resultsSection.style.display = 'none';
        hideError();
        fileInput.value = '';
    });

    // Predict button
    predictBtn.addEventListener('click', () => {
        if (selectedFile) {
            runPrediction(selectedFile);
        }
    });

    // Clear history
    clearHistoryBtn.addEventListener('click', async () => {
        try {
            await fetch('/clear-history', { method: 'POST' });
            historyList.innerHTML = '<p class="empty-history">No predictions yet. Upload an image to get started.</p>';
        } catch (err) {
            console.error('Failed to clear history:', err);
        }
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('image/')) {
            showError('Please select a valid image file (JPG, PNG, BMP).');
            return;
        }

        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewContainer.style.display = 'block';
            uploadArea.style.display = 'none';
            predictBtn.disabled = false;
            resultsSection.style.display = 'none';
            hideError();
        };
        reader.readAsDataURL(file);
    }

    async function runPrediction(file) {
        setLoading(true);
        hideError();
        resultsSection.style.display = 'none';

        const formData = new FormData();
        formData.append('image', file);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData,
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Prediction failed.');
            }

            displayResults(data);
            addToHistory(data, file);

        } catch (err) {
            showError(err.message);
        } finally {
            setLoading(false);
        }
    }

    function displayResults(data) {
        resultsSection.style.display = 'block';

        document.getElementById('resultImage').src = data.image_url || previewImage.src;
        document.getElementById('predictedClass').textContent = data.predicted_grain;

        const confidence = (data.confidence * 100).toFixed(1);
        document.getElementById('confidenceValue').textContent = confidence + '%';
        document.getElementById('confidenceFill').style.width = confidence + '%';

        // Probability bars
        const probContainer = document.getElementById('probabilityBars');
        probContainer.innerHTML = '';

        const sorted = Object.entries(data.probabilities)
            .sort((a, b) => b[1] - a[1]);

        sorted.forEach(([className, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const row = document.createElement('div');
            row.className = 'prob-row';
            row.innerHTML = `
                <span class="prob-label">${className}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: ${pct}%"></div>
                </div>
                <span class="prob-value">${pct}%</span>
            `;
            probContainer.appendChild(row);
        });
    }

    function addToHistory(data, file) {
        const emptyMsg = historyList.querySelector('.empty-history');
        if (emptyMsg) emptyMsg.remove();

        const item = document.createElement('div');
        item.className = 'history-item';
        const now = new Date().toLocaleTimeString();
        item.innerHTML = `
            <img src="${data.image_url || previewImage.src}" alt="${file.name}">
            <div class="history-info">
                <strong>${data.predicted_grain}</strong>
                <span>${(data.confidence * 100).toFixed(1)}% confidence</span>
                <small>${now}</small>
            </div>
        `;

        historyList.insertBefore(item, historyList.firstChild);

        // Keep only last 10
        while (historyList.children.length > 10) {
            historyList.removeChild(historyList.lastChild);
        }
    }

    function setLoading(loading) {
        predictBtn.disabled = loading;
        document.querySelector('.btn-text').textContent = loading ? 'Classifying...' : 'Classify Grain';
        spinner.style.display = loading ? 'inline-block' : 'none';
    }

    function showError(message) {
        errorBanner.textContent = message;
        errorBanner.style.display = 'block';
    }

    function hideError() {
        errorBanner.style.display = 'none';
    }
});
