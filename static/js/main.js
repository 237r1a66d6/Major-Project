// Global variables
let currentFile = null;
let currentResults = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Page loaded, initializing...');
    try {
        loadCurrentUser();
        initializeUpload();
        loadModelInfo();
        console.log('✓ Initialization complete');
    } catch (error) {
        console.error('Initialization error:', error);
    }
});

// Load current user information
async function loadCurrentUser() {
    const authActions = document.getElementById('authActions');
    const profileMenuContainer = document.getElementById('profileMenuContainer');

    try {
        const response = await fetch('/api/auth-status', { cache: 'no-store' });
        if (!response.ok) {
            console.error('Failed to load user info');
            if (authActions) authActions.style.display = 'flex';
            if (profileMenuContainer) profileMenuContainer.style.display = 'none';
            return;
        }

        const auth = await response.json();
        if (!auth.authenticated || !auth.user) {
            if (authActions) authActions.style.display = 'flex';
            if (profileMenuContainer) profileMenuContainer.style.display = 'none';
            return;
        }

        const user = auth.user;

        if (authActions) authActions.style.display = 'none';
        if (profileMenuContainer) profileMenuContainer.style.display = 'flex';
        
        // Update user display
        document.getElementById('userName').textContent = user.name.split(' ')[0];
        document.getElementById('userFullName').textContent = user.name;
        document.getElementById('userEmail').textContent = user.email;
        document.getElementById('userPhone').textContent = user.phone_number;
        
        console.log('✓ User info loaded:', user.name);
    } catch (error) {
        console.error('Error loading user info:', error);
        if (authActions) authActions.style.display = 'flex';
        if (profileMenuContainer) profileMenuContainer.style.display = 'none';
    }
}

async function ensureAuthenticatedForUpload() {
    try {
        const response = await fetch('/api/auth-status', { cache: 'no-store' });
        if (!response.ok) {
            window.location.href = '/register';
            return false;
        }

        const auth = await response.json();
        if (!auth.authenticated) {
            window.location.href = '/register';
            return false;
        }
        return true;
    } catch (error) {
        console.error('Auth check failed:', error);
        window.location.href = '/register';
        return false;
    }
}

// Navigation
function showSection(sectionName, event) {
    // Hide all sections
    document.querySelectorAll('.section').forEach(section => {
        section.classList.remove('active');
    });
    
    // Remove active class from all nav buttons
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Show selected section
    document.getElementById(`${sectionName}-section`).classList.add('active');
    
    // Add active class to clicked button
    if (event && event.target) {
        event.target.closest('.nav-btn').classList.add('active');
    } else {
        // Fallback: find button by section name
        const buttons = document.querySelectorAll('.nav-btn');
        buttons.forEach(btn => {
            if (btn.textContent.toLowerCase().includes(sectionName)) {
                btn.classList.add('active');
            }
        });
    }
    
    // Load data for specific sections
    if (sectionName === 'history') {
        loadHistory();
    } else if (sectionName === 'stats') {
        loadStatistics();
    }
}

// Upload functionality
function initializeUpload() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    
    if (!uploadArea) {
        console.error('Upload area not found!');
        return;
    }
    
    if (!fileInput) {
        console.error('File input not found!');
        return;
    }
    
    console.log('✓ Upload elements found, setting up handlers...');
    
    // Prevent default drag behaviors on document
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        document.body.addEventListener(eventName, preventDefaults, false);
    });
    
    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }
    
    // Click to upload (but not when clicking on the browse button)
    uploadArea.addEventListener('click', async (e) => {
        console.log('Upload area clicked');
        // Don't trigger if clicking on the label/button itself
        if (e.target.tagName !== 'LABEL' && e.target.tagName !== 'INPUT') {
            const ok = await ensureAuthenticatedForUpload();
            if (!ok) return;
            fileInput.click();
        }
    });

    // Intercept label-based browse click and enforce auth first.
    const browseLabel = document.querySelector('label[for="fileInput"]');
    if (browseLabel) {
        browseLabel.addEventListener('click', async (e) => {
            e.preventDefault();
            const ok = await ensureAuthenticatedForUpload();
            if (!ok) return;
            fileInput.click();
        });
    }
    
    // File input change
    fileInput.addEventListener('change', handleFileSelect);
    console.log('✓ File input change handler attached');
    
    // Drag and drop
    uploadArea.addEventListener('dragenter', (e) => {
        console.log('Drag enter');
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
        uploadArea.classList.add('drag-over');
    });
    
    uploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        // Only remove if leaving the upload area itself, not child elements
        if (e.target === uploadArea) {
            uploadArea.classList.remove('drag-over');
        }
    });
    
    uploadArea.addEventListener('drop', async (e) => {
        console.log('Drop event triggered');
        e.preventDefault();
        uploadArea.classList.remove('drag-over');

        // Capture files before any await; DataTransfer can be lost after async gaps.
        const droppedFiles = Array.from(e.dataTransfer?.files || []);
        console.log('Files dropped:', droppedFiles.length);

        const ok = await ensureAuthenticatedForUpload();
        if (!ok) return;

        if (droppedFiles.length > 0) {
            handleFile(droppedFiles[0]);
        }
    });
    
    console.log('✓ Drag and drop handlers attached');
}

function handleFileSelect(event) {
    const files = event.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    console.log('File selected:', file.name, file.type, file.size);
    
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp'];
    if (!validTypes.includes(file.type)) {
        console.error('Invalid file type:', file.type);
        alert('Please upload a valid image file (PNG, JPG, JPEG, or BMP)');
        return;
    }
    
    // Validate file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        console.error('File too large:', file.size);
        alert('File size must be less than 16MB');
        return;
    }
    
    currentFile = file;
    console.log('✓ File validation passed, loading preview...');
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        console.log('✓ File loaded, displaying preview');
        document.getElementById('previewImage').src = e.target.result;
        document.getElementById('uploadArea').style.display = 'none';
        document.getElementById('previewSection').style.display = 'block';
    };
    reader.onerror = (e) => {
        console.error('FileReader error:', e);
        alert('Error reading file. Please try again.');
    };
    reader.readAsDataURL(file);
}

function resetUpload() {
    currentFile = null;
    currentResults = null;
    
    document.getElementById('fileInput').value = '';
    document.getElementById('uploadArea').style.display = 'block';
    document.getElementById('previewSection').style.display = 'none';
    document.getElementById('loadingIndicator').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'none';
}

// Analysis
async function analyzeImage() {
    const ok = await ensureAuthenticatedForUpload();
    if (!ok) return;

    if (!currentFile) {
        alert('Please select an image first');
        return;
    }
    
    console.log('Starting image analysis...');
    
    // Show loading
    document.getElementById('previewSection').style.display = 'none';
    document.getElementById('loadingIndicator').style.display = 'block';
    
    // Create form data
    const formData = new FormData();
    formData.append('file', currentFile);
    
    try {
        console.log('Sending request to /api/predict...');
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        console.log('Response status:', response.status);
        
        const results = await response.json();
        console.log('Results:', results);
        
        // Check if there's an error in the response
        if (results.error) {
            throw new Error(results.error);
        }
        
        if (!response.ok) {
            throw new Error(results.error || 'Prediction failed');
        }
        
        currentResults = results;
        
        // Hide loading and show results
        console.log('Displaying results...');
        document.getElementById('loadingIndicator').style.display = 'none';
        displayResults(results);
        
    } catch (error) {
        console.error('Error:', error);
        alert(`An error occurred during analysis: ${error.message}\nPlease check the console for details.`);
        document.getElementById('loadingIndicator').style.display = 'none';
        document.getElementById('previewSection').style.display = 'block';
    }
}

function displayResults(results) {
    console.log('Displaying results:', results);
    
    // Show results section
    document.getElementById('resultsSection').style.display = 'block';
    
    // Display visualization
    if (results.visualization) {
        document.getElementById('resultImage').src = `data:image/png;base64,${results.visualization}`;
    }
    
    // Display Grad-CAM if available
    if (results.gradcam_data) {
        const gradcamSection = document.getElementById('gradcamSection');
        gradcamSection.style.display = 'block';
        document.getElementById('gradcamImage').src = `data:image/png;base64,${results.gradcam_data}`;
        
        // Display region analysis if available
        if (results.region_analysis && results.region_analysis.coverage_percentage !== undefined) {
            const coverageElement = document.getElementById('coveragePercent');
            const focusPatternElement = document.getElementById('focusPattern');
            
            if (coverageElement) {
                coverageElement.textContent = `${results.region_analysis.coverage_percentage.toFixed(1)}%`;
            }
            
            if (focusPatternElement && results.region_analysis.attention_pattern) {
                const centerX = results.region_analysis.attention_pattern.center_x || 0;
                const centerY = results.region_analysis.attention_pattern.center_y || 0;
                focusPatternElement.textContent = `Localized (${centerX.toFixed(0)}%, ${centerY.toFixed(0)}%)`;
            }
        }
    } else {
        const gradcamSection = document.getElementById('gradcamSection');
        if (gradcamSection) {
            gradcamSection.style.display = 'none';
        }
    }
    
    // Display diagnosis
    const diagnosisElement = document.getElementById('diagnosis');
    if (diagnosisElement && results.prediction) {
        diagnosisElement.textContent = results.prediction;
        diagnosisElement.className = `result-value diagnosis-${results.prediction.toLowerCase()}`;
    }
    
    // Display confidence
    if (results.confidence !== undefined) {
        const confidencePercent = (results.confidence * 100).toFixed(2);
        const confidenceValueElement = document.getElementById('confidenceValue');
        const confidenceProgressElement = document.getElementById('confidenceProgress');
        
        if (confidenceValueElement) {
            confidenceValueElement.textContent = `${confidencePercent}%`;
        }
        
        if (confidenceProgressElement) {
            confidenceProgressElement.style.width = `${confidencePercent}%`;
            
            // Set confidence color
            if (results.confidence >= 0.9) {
                confidenceProgressElement.style.background = 'var(--secondary-color)';
            } else if (results.confidence >= 0.7) {
                confidenceProgressElement.style.background = 'var(--warning-color)';
            } else {
                confidenceProgressElement.style.background = 'var(--danger-color)';
            }
        }
    }
    
    // Display risk assessment with proper null checks
    const riskElement = document.getElementById('riskLevel');
    const riskScoreElement = document.querySelector('#riskScore span');
    const dangerProbElement = document.querySelector('#dangerProb span');
    
    if (results.risk_assessment && typeof results.risk_assessment === 'object') {
        // New comprehensive risk assessment
        if (riskElement && results.risk_assessment.risk_level) {
            riskElement.textContent = results.risk_assessment.risk_level;
            
            // Set risk color based on level
            riskElement.className = 'result-value risk-badge';
            const riskLevel = results.risk_assessment.risk_level.toUpperCase();
            if (riskLevel.includes('CRITICAL') || riskLevel.includes('VERY HIGH')) {
                riskElement.classList.add('risk-critical');
            } else if (riskLevel.includes('HIGH')) {
                riskElement.classList.add('risk-high');
            } else if (riskLevel.includes('MODERATE')) {
                riskElement.classList.add('risk-moderate');
            } else {
                riskElement.classList.add('risk-low');
            }
        }
        
        // Display risk score
        if (riskScoreElement && results.risk_assessment.risk_score !== undefined) {
            riskScoreElement.textContent = results.risk_assessment.risk_score;
        }
        
        // Display danger probability
        if (dangerProbElement && results.risk_assessment.danger_probability !== undefined) {
            const dangerProb = (results.risk_assessment.danger_probability * 100).toFixed(2);
            dangerProbElement.textContent = `${dangerProb}%`;
        }
    } else if (results.risk_level) {
        // Fallback to simple risk level
        if (riskElement) {
            riskElement.textContent = results.risk_level;
            riskElement.className = 'result-value risk-badge';
            
            if (results.risk_level.includes('High')) {
                riskElement.classList.add('risk-high');
            } else if (results.risk_level.includes('Moderate')) {
                riskElement.classList.add('risk-moderate');
            } else {
                riskElement.classList.add('risk-low');
            }
        }
        
        // Use pharyngitis probability as danger probability
        if (dangerProbElement && results.probabilities && results.probabilities.Pharyngitis !== undefined) {
            const dangerProb = (results.probabilities.Pharyngitis * 100).toFixed(2);
            dangerProbElement.textContent = `${dangerProb}%`;
        }
        
        // Calculate risk score from confidence
        if (riskScoreElement && results.confidence !== undefined) {
            let score = 1;
            if (results.prediction === 'Pharyngitis') {
                if (results.confidence >= 0.9) score = 5;
                else if (results.confidence >= 0.8) score = 4;
                else if (results.confidence >= 0.7) score = 3;
                else if (results.confidence >= 0.6) score = 2;
            }
            riskScoreElement.textContent = score;
        }
    }
    
    // Display probabilities
    if (results.probabilities) {
        const normalProb = results.probabilities.Normal !== undefined ? 
            (results.probabilities.Normal * 100).toFixed(1) : '0.0';
        const pharyngitisProb = results.probabilities.Pharyngitis !== undefined ? 
            (results.probabilities.Pharyngitis * 100).toFixed(1) : '0.0';
        
        const normalProbBar = document.getElementById('normalProb');
        const normalProbValue = document.getElementById('normalProbValue');
        const pharyngitisProbBar = document.getElementById('pharyngitisProb');
        const pharyngitisProbValue = document.getElementById('pharyngitisProbValue');
        
        if (normalProbBar) normalProbBar.style.width = `${normalProb}%`;
        if (normalProbValue) normalProbValue.textContent = `${normalProb}%`;
        
        if (pharyngitisProbBar) pharyngitisProbBar.style.width = `${pharyngitisProb}%`;
        if (pharyngitisProbValue) pharyngitisProbValue.textContent = `${pharyngitisProb}%`;
    }
    
    // Display recommendations
    displayRecommendations(results);
}

function displayRecommendations(results) {
    const recommendationsDiv = document.getElementById('recommendations');
    let recommendations = [];
    
    if (results.prediction === 'Normal') {
        recommendations = [
            'No signs of pharyngitis detected',
            'Continue routine health monitoring',
            'Maintain good oral hygiene',
            'Consult a doctor if symptoms develop'
        ];
    } else {
        if (results.confidence >= 0.9) {
            recommendations = [
                'High confidence detection of pharyngitis',
                'Consult a healthcare professional immediately',
                'Consider antibiotics if bacterial infection is confirmed',
                'Rest and stay hydrated',
                'Avoid smoking and irritants'
            ];
        } else if (results.confidence >= 0.7) {
            recommendations = [
                'Moderate confidence detection of pharyngitis',
                'Schedule an appointment with your doctor',
                'Monitor symptoms closely',
                'Stay hydrated and get plenty of rest',
                'Consider over-the-counter pain relief'
            ];
        } else {
            recommendations = [
                'Uncertain diagnosis - professional evaluation recommended',
                'Consult a healthcare professional for accurate diagnosis',
                'Monitor your symptoms',
                'Take additional images if condition persists'
            ];
        }
    }
    
    const ul = document.createElement('ul');
    recommendations.forEach(rec => {
        const li = document.createElement('li');
        li.textContent = rec;
        ul.appendChild(li);
    });
    
    recommendationsDiv.innerHTML = '';
    recommendationsDiv.appendChild(ul);
}

// History
async function loadHistory() {
    const historyContent = document.getElementById('historyContent');
    historyContent.innerHTML = '<div class="loading-indicator"><div class="spinner"></div><p>Loading history...</p></div>';
    
    try {
        const response = await fetch('/api/history');
        const history = await response.json();
        
        if (history.length === 0) {
            historyContent.innerHTML = '<p style="text-align: center; color: var(--text-secondary);">No prediction history available</p>';
            return;
        }
        
        historyContent.innerHTML = '';
        
        // Reverse to show newest first
        history.reverse().forEach(item => {
            const card = createHistoryCard(item);
            historyContent.appendChild(card);
        });
        
    } catch (error) {
        console.error('Error loading history:', error);
        historyContent.innerHTML = '<p style="text-align: center; color: var(--danger-color);">Error loading history</p>';
    }
}

function createHistoryCard(item) {
    const card = document.createElement('div');
    card.className = 'history-card';
    
    const date = new Date(item.timestamp);
    const dateStr = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
    
    const diagnosisClass = item.prediction === 'Normal' ? 'diagnosis-normal' : 'diagnosis-pharyngitis';
    const confidencePercent = (item.confidence * 100).toFixed(1);
    
    card.innerHTML = `
        <div class="history-card-header">
            <span class="history-date">${dateStr}</span>
        </div>
        <div class="history-diagnosis ${diagnosisClass}">
            ${item.prediction}
        </div>
        <div class="history-confidence">
            Confidence: ${confidencePercent}%
        </div>
        <div class="history-risk">
            Risk: ${item.risk_level}
        </div>
    `;
    
    return card;
}

// Statistics
async function loadStatistics() {
    const statsContent = document.getElementById('statsContent');
    statsContent.innerHTML = '<div class="loading-indicator"><div class="spinner"></div><p>Loading statistics...</p></div>';
    
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        
        statsContent.innerHTML = '';
        
        // Create stat cards
        const cards = [
            {
                icon: 'fa-chart-line',
                value: stats.total_predictions,
                label: 'Total Predictions'
            },
            {
                icon: 'fa-check-circle',
                value: stats.normal_count,
                label: 'Normal Cases'
            },
            {
                icon: 'fa-exclamation-triangle',
                value: stats.pharyngitis_count,
                label: 'Pharyngitis Cases'
            },
            {
                icon: 'fa-percentage',
                value: stats.average_confidence ? `${(stats.average_confidence * 100).toFixed(1)}%` : 'N/A',
                label: 'Average Confidence'
            }
        ];
        
        cards.forEach(cardData => {
            const card = document.createElement('div');
            card.className = 'stat-card';
            card.innerHTML = `
                <i class="fas ${cardData.icon} stat-icon"></i>
                <div class="stat-value">${cardData.value}</div>
                <div class="stat-label">${cardData.label}</div>
            `;
            statsContent.appendChild(card);
        });
        
        // Add Upload History Chart button
        const historyChartBtn = document.createElement('button');
        historyChartBtn.className = 'btn btn-primary';
        historyChartBtn.style.marginTop = '20px';
        historyChartBtn.innerHTML = '<i class="fas fa-chart-line"></i> View Upload History Graph';
        historyChartBtn.onclick = showUploadHistoryChart;
        statsContent.appendChild(historyChartBtn);
        
    } catch (error) {
        console.error('Error loading statistics:', error);
        statsContent.innerHTML = '<p style="text-align: center; color: var(--danger-color);">Error loading statistics</p>';
    }
}

// Dataset Analysis
async function loadDatasetAnalysis() {
    const statsContent = document.getElementById('statsContent');
    
    // Add loading indicator
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'loading-indicator';
    loadingDiv.innerHTML = '<div class="spinner"></div><p>Analyzing dataset...</p>';
    statsContent.appendChild(loadingDiv);
    
    try {
        const response = await fetch('/api/analyze-dataset');
        const analysis = await response.json();
        
        // Remove loading indicator
        loadingDiv.remove();
        
        // Create dataset analysis section
        const analysisSection = document.createElement('div');
        analysisSection.className = 'dataset-analysis';
        analysisSection.innerHTML = `
            <h3><i class="fas fa-microscope"></i> Dataset Analysis Report</h3>
            
            <div class="analysis-grid">
                <div class="analysis-card">
                    <h4>Dataset Structure</h4>
                    <p><strong>Total Images:</strong> ${analysis.structure.total_images}</p>
                    <p><strong>Classes:</strong> ${analysis.structure.num_classes}</p>
                    <p><strong>Class Distribution:</strong></p>
                    <ul>
                        ${Object.entries(analysis.structure.class_distribution).map(([cls, count]) => 
                            `<li>${cls}: ${count} images</li>`
                        ).join('')}
                    </ul>
                </div>
                
                <div class="analysis-card">
                    <h4>Image Properties</h4>
                    <p><strong>Avg Resolution:</strong> ${analysis.properties.avg_resolution[0]}x${analysis.properties.avg_resolution[1]}</p>
                    <p><strong>Avg Brightness:</strong> ${analysis.properties.avg_brightness.toFixed(2)}</p>
                    <p><strong>Avg Contrast:</strong> ${analysis.properties.avg_contrast.toFixed(2)}</p>
                </div>
                
                <div class="analysis-card">
                    <h4>Class Characteristics</h4>
                    ${Object.entries(analysis.class_characteristics).map(([cls, chars]) => `
                        <div class="class-info">
                            <strong>${cls}:</strong>
                            <p>Brightness: ${chars.avg_brightness.toFixed(2)}</p>
                            <p>Contrast: ${chars.avg_contrast.toFixed(2)}</p>
                        </div>
                    `).join('')}
                </div>
                
                <div class="analysis-card">
                    <h4>Dataset Weaknesses</h4>
                    ${analysis.weaknesses.map(w => `
                        <div class="weakness-item ${w.severity.toLowerCase()}">
                            <strong>[${w.severity}]</strong> ${w.issue}
                            <p><em>Recommendation:</em> ${w.recommendation}</p>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
        
        statsContent.appendChild(analysisSection);
        
    } catch (error) {
        console.error('Error analyzing dataset:', error);
        loadingDiv.innerHTML = '<p style="text-align: center; color: var(--danger-color);">Error analyzing dataset</p>';
    }
}

// Show Upload History Chart
async function showUploadHistoryChart() {
    const statsContent = document.getElementById('statsContent');
    
    // Check if chart already exists, if so remove it
    const existingChart = document.getElementById('historyChartSection');
    if (existingChart) {
        existingChart.remove();
        return;
    }
    
    // Add loading indicator
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'loading-indicator';
    loadingDiv.innerHTML = '<div class="spinner"></div><p>Loading upload history...</p>';
    statsContent.appendChild(loadingDiv);
    
    try {
        const response = await fetch('/api/history');
        const history = await response.json();
        
        // Remove loading indicator
        loadingDiv.remove();
        
        if (!history || history.length === 0) {
            const noDataDiv = document.createElement('div');
            noDataDiv.className = 'no-data-message';
            noDataDiv.innerHTML = '<p>No upload history available yet. Start by uploading and analyzing some images!</p>';
            statsContent.appendChild(noDataDiv);
            return;
        }
        
        // Create chart section
        const chartSection = document.createElement('div');
        chartSection.id = 'historyChartSection';
        chartSection.className = 'history-chart-section';
        chartSection.innerHTML = `
            <div class="chart-header">
                <h3><i class="fas fa-chart-line"></i> Upload History Over Time</h3>
                <button class="btn-close" onclick="document.getElementById('historyChartSection').remove()">
                    <i class="fas fa-times"></i>
                </button>
            </div>
            <div class="chart-container">
                <canvas id="uploadHistoryChart"></canvas>
            </div>
            <div class="chart-container" style="margin-top: 30px;">
                <canvas id="predictionPieChart"></canvas>
            </div>
            <div class="chart-legend">
                <div class="legend-item">
                    <span class="legend-color" style="background: #4CAF50;"></span>
                    <span>Normal</span>
                </div>
                <div class="legend-item">
                    <span class="legend-color" style="background: #f44336;"></span>
                    <span>Pharyngitis</span>
                </div>
            </div>
        `;
        statsContent.appendChild(chartSection);
        
        // Prepare data for charts
        const sortedHistory = history.sort((a, b) => {
            const dateA = new Date(a.timestamp);
            const dateB = new Date(b.timestamp);
            return dateA - dateB;
        });
        
        // Group by date
        const dateGroups = {};
        const normalByDate = {};
        const pharyngitisByDate = {};
        
        sortedHistory.forEach(item => {
            const date = new Date(item.timestamp).toLocaleDateString();
            if (!dateGroups[date]) {
                dateGroups[date] = 0;
                normalByDate[date] = 0;
                pharyngitisByDate[date] = 0;
            }
            dateGroups[date]++;
            if (item.prediction.toLowerCase() === 'normal') {
                normalByDate[date]++;
            } else {
                pharyngitisByDate[date]++;
            }
        });
        
        const dates = Object.keys(dateGroups);
        const counts = Object.values(dateGroups);
        const normalCounts = dates.map(d => normalByDate[d]);
        const pharyngitisCounts = dates.map(d => pharyngitisByDate[d]);
        
        // Count totals for pie chart
        const totalNormal = sortedHistory.filter(h => h.prediction.toLowerCase() === 'normal').length;
        const totalPharyngitis = sortedHistory.filter(h => h.prediction.toLowerCase() !== 'normal').length;
        
        // Create line chart
        const ctx = document.getElementById('uploadHistoryChart').getContext('2d');
        new Chart(ctx, {
            type: 'line',
            data: {
                labels: dates,
                datasets: [
                    {
                        label: 'Normal',
                        data: normalCounts,
                        borderColor: '#4CAF50',
                        backgroundColor: 'rgba(76, 175, 80, 0.1)',
                        borderWidth: 3,
                        fill: true,
                        tension: 0.4
                    },
                    {
                        label: 'Pharyngitis',
                        data: pharyngitisCounts,
                        borderColor: '#f44336',
                        backgroundColor: 'rgba(244, 67, 54, 0.1)',
                        borderWidth: 3,
                        fill: true,
                        tension: 0.4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    title: {
                        display: true,
                        text: 'Predictions Over Time',
                        font: {
                            size: 18,
                            weight: 'bold'
                        }
                    },
                    legend: {
                        display: true,
                        position: 'top'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: {
                            stepSize: 1
                        },
                        title: {
                            display: true,
                            text: 'Number of Predictions'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Date'
                        }
                    }
                }
            }
        });
        
        // Create pie chart
        const pieCtx = document.getElementById('predictionPieChart').getContext('2d');
        new Chart(pieCtx, {
            type: 'doughnut',
            data: {
                labels: ['Normal', 'Pharyngitis'],
                datasets: [{
                    data: [totalNormal, totalPharyngitis],
                    backgroundColor: ['#4CAF50', '#f44336'],
                    borderWidth: 2,
                    borderColor: '#fff'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    title: {
                        display: true,
                        text: 'Overall Prediction Distribution',
                        font: {
                            size: 18,
                            weight: 'bold'
                        }
                    },
                    legend: {
                        display: true,
                        position: 'bottom'
                    }
                }
            }
        });
        
    } catch (error) {
        console.error('Error loading upload history:', error);
        loadingDiv.innerHTML = '<p style="text-align: center; color: var(--danger-color);">Error loading upload history</p>';
    }
}

// Model Info
async function loadModelInfo() {
    try {
        const response = await fetch('/api/model-info');
        const info = await response.json();
        
        document.getElementById('modelArch').textContent = info.architecture;
        document.getElementById('modelDevice').textContent = info.device;
        document.getElementById('modelClasses').textContent = info.num_classes;
        document.getElementById('modelInputSize').textContent = `${info.input_size[0]}x${info.input_size[1]}`;
        
    } catch (error) {
        console.error('Error loading model info:', error);
    }
}

// Download Results
async function downloadResults() {
    if (!currentResults) {
        alert('No results to download');
        return;
    }

    try {
        const response = await fetch('/api/report/pdf', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                result: currentResults,
                filename: `diagnosis_report_${Date.now()}.pdf`
            })
        });

        if (response.status === 401) {
            window.location.href = '/register';
            return;
        }

        if (!response.ok) {
            let errorMsg = 'Failed to generate PDF report';
            try {
                const err = await response.json();
                errorMsg = err.error || errorMsg;
            } catch (e) {
                // ignore JSON parse failure and keep default message
            }
            throw new Error(errorMsg);
        }

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const downloadAnchor = document.createElement('a');
        downloadAnchor.href = url;
        downloadAnchor.download = `diagnosis_report_${Date.now()}.pdf`;
        document.body.appendChild(downloadAnchor);
        downloadAnchor.click();
        downloadAnchor.remove();
        window.URL.revokeObjectURL(url);
    } catch (error) {
        console.error('Error downloading PDF report:', error);
        alert(`Could not generate PDF report: ${error.message}`);
    }
}
