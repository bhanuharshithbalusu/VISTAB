/**
 * MedStrip AI — Frontend Application Logic
 * Handles image upload, OCR extraction, and result display.
 */

document.addEventListener('DOMContentLoaded', () => {
    // ============ DOM Elements ============
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const previewImage = document.getElementById('preview-image');
    const btnClear = document.getElementById('btn-clear');
    const btnExtract = document.getElementById('btn-extract');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    const errorSection = document.getElementById('error-section');
    const errorMessage = document.getElementById('error-message');
    const btnTryAgain = document.getElementById('btn-try-again');
    const btnErrorRetry = document.getElementById('btn-error-retry');
    const uploadSection = document.getElementById('upload-section');

    let selectedFile = null;
    let processingSteps = null;

    // ── OCR Engine picker ──────────────────────────────────────────────────
    let selectedEngine = 'easyocr';
    const engineButtons = document.querySelectorAll('.engine-option');
    const headerLabel   = document.getElementById('header-engine-label');
    const aiEnhanceRow  = document.getElementById('ai-enhance-row');

    engineButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            engineButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            selectedEngine = btn.dataset.engine;
            if (headerLabel) {
                headerLabel.textContent = selectedEngine === 'surya' ? 'Surya OCR Engine' : 'EasyOCR Engine';
            }
            // AI Enhance not available for Surya
            if (aiEnhanceRow) {
                aiEnhanceRow.style.opacity = selectedEngine === 'surya' ? '0.4' : '1';
                aiEnhanceRow.style.pointerEvents = selectedEngine === 'surya' ? 'none' : 'auto';
            }
        });
    });

    // AI enhance toggle
    const aiEnhanceCheckbox = document.getElementById('toggle-ai-enhance');
    let aiEnhance = false;
    if (aiEnhanceCheckbox) {
        aiEnhanceCheckbox.addEventListener('change', () => {
            aiEnhance = aiEnhanceCheckbox.checked;
        });
    }

    // ============ Upload Handlers ============

    // Click to upload
    uploadZone.addEventListener('click', () => fileInput.click());

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag & Drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Handle selected file
    function handleFile(file) {
        const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff', 'image/webp'];
        if (!validTypes.includes(file.type)) {
            showError('Please upload a valid image file (PNG, JPG, BMP, TIFF, or WebP)');
            return;
        }

        selectedFile = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadZone.style.display = 'none';
            previewContainer.style.display = 'block';
            btnExtract.style.display = 'flex';
        };
        reader.readAsDataURL(file);
    }

    // Clear selection
    btnClear.addEventListener('click', () => {
        resetUpload();
    });

    function resetUpload() {
        selectedFile = null;
        processingSteps = null;
        fileInput.value = '';
        previewImage.src = '';
        uploadZone.style.display = 'block';
        previewContainer.style.display = 'none';
        btnExtract.style.display = 'none';
        resultsSection.style.display = 'none';
        errorSection.style.display = 'none';
        loadingSection.style.display = 'none';
        uploadSection.style.display = 'block';
    }

    // ============ Extract Text ============

    btnExtract.addEventListener('click', () => {
        if (!selectedFile) return;
        extractText();
    });

    async function extractText() {
        // Show loading
        uploadSection.style.display = 'none';
        resultsSection.style.display = 'none';
        errorSection.style.display = 'none';
        loadingSection.style.display = 'block';

        // Animate loading steps
        animateLoadingSteps();

        try {
            const formData = new FormData();
            formData.append('image', selectedFile);
            formData.append('engine', selectedEngine);
            formData.append('enhance', aiEnhance ? 'true' : 'false');

            const response = await fetch('/api/extract', {
                method: 'POST',
                body: formData,
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Extraction failed');
            }

            if (data.success) {
                processingSteps = data.processing_steps;
                showResults(data);
            } else {
                throw new Error('Extraction returned no data');
            }

        } catch (err) {
            showError(err.message);
        }
    }

    // ============ Loading Animation ============

    function animateLoadingSteps() {
        const steps = document.querySelectorAll('.loading-step');
        let current = 0;

        const interval = setInterval(() => {
            if (current < steps.length) {
                if (current > 0) {
                    steps[current - 1].classList.remove('active');
                    steps[current - 1].classList.add('completed');
                }
                steps[current].classList.add('active');
                current++;
            } else {
                clearInterval(interval);
            }
        }, 1500);

        // Store interval to clear later if needed
        window._loadingInterval = interval;
    }

    // ============ Show Results ============

    function showResults(data) {
        if (window._loadingInterval) clearInterval(window._loadingInterval);

        loadingSection.style.display = 'none';
        uploadSection.style.display = 'none';

        // Update stats
        document.getElementById('stat-fragments').textContent = data.num_fragments;
        document.getElementById('stat-regions').textContent = data.num_regions;

        // Engine stat
        const engineEl = document.getElementById('stat-engine');
        if (engineEl) {
            engineEl.textContent = data.engine === 'surya' ? 'Surya 🔬' : 'EasyOCR ⚡';
            engineEl.style.color = data.engine === 'surya' ? 'var(--accent-cyan)' : 'var(--accent-emerald)';
        }

        // AI Enhanced stat
        const enhancedEl = document.getElementById('stat-enhanced');
        if (enhancedEl) {
            enhancedEl.textContent = data.ai_enhanced ? 'Yes ⚡' : 'No';
            enhancedEl.style.color = data.ai_enhanced ? 'var(--accent-amber)' : '';
        }

        // Calculate avg confidence
        if (data.fragments && data.fragments.length > 0) {
            const avgConf = data.fragments.reduce((sum, f) => sum + f.confidence, 0) / data.fragments.length;
            document.getElementById('stat-confidence').textContent = Math.round(avgConf * 100) + '%';
        } else {
            document.getElementById('stat-confidence').textContent = 'N/A';
        }

        // ── Tablet Matches ──────────────────────────────────────────────────
        renderTabletMatches(data.tablet_matches || [], data.ai_report);

        // ── AI Medicine Report ──────────────────────────────────────────────
        renderAIReport(data.ai_report);

        // Pipeline images
        if (processingSteps) {
            showPipelineStep('original');
            setupPipelineTabs();
        }

        resultsSection.style.display = 'block';

        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // ── Tablet Matches Renderer (uses AI-verified data) ──────────────────────

    function renderTabletMatches(matches, aiReport) {
        const body  = document.getElementById('tablet-results-body');
        const badge = document.getElementById('match-count-badge');

        body.innerHTML = '';

        // Use AI report as primary source for the identification card
        if (aiReport && aiReport.medicine_name && aiReport.medicine_name !== 'Unknown') {
            badge.textContent = 'AI Verified ✓';
            badge.style.background = 'rgba(16,185,129,0.1)';
            badge.style.color = 'var(--accent-emerald)';

            const m = matches && matches.length > 0 ? matches[0] : {};

            body.innerHTML = `
                <div class="tablet-single">
                    <div class="tablet-name-block">
                        <span class="tablet-pill-icon">💊</span>
                        <div>
                            <div class="tablet-main-name">${escapeHtml(aiReport.medicine_name)}</div>
                            <div class="tablet-mfr-line">
                                ${aiReport.manufacturer ? `<span>${escapeHtml(aiReport.manufacturer)}</span>` : ''}
                                ${aiReport.type ? `<span class="tablet-type-chip">${escapeHtml(aiReport.type)}</span>` : ''}
                            </div>
                        </div>
                    </div>

                    ${aiReport.composition ? `
                    <div class="tablet-info-row">
                        <span class="ti-label">Composition</span>
                        <span class="ti-value ti-composition">${escapeHtml(aiReport.composition)}</span>
                    </div>` : ''}

                    <div class="tablet-meta-row">
                        ${m.pack_size ? `<div class="tablet-meta-chip">📦 ${escapeHtml(m.pack_size)}</div>` : ''}
                        ${m.price     ? `<div class="tablet-meta-chip">₹${escapeHtml(m.price)}</div>` : ''}
                    </div>
                </div>`;
            return;
        }

        // Fallback: raw DB match (only if AI failed)
        if (!matches || matches.length === 0) {
            badge.textContent = 'No match';
            badge.style.background = 'rgba(244,63,94,0.1)';
            badge.style.color      = 'var(--accent-rose)';
            body.innerHTML = `
                <div class="no-text-found">
                    <div class="empty-icon">💊</div>
                    <p>No tablet match found. Try a clearer image.</p>
                </div>`;
            return;
        }

        const m = matches[0];
        badge.textContent = `${m.confidence}% match (DB)`;
        badge.style.background = 'rgba(245,158,11,0.1)';
        badge.style.color = 'var(--accent-amber)';

        body.innerHTML = `
            <div class="tablet-single">
                <div class="tablet-name-block">
                    <span class="tablet-pill-icon">💊</span>
                    <div>
                        <div class="tablet-main-name">${escapeHtml(m.name)}</div>
                        <div class="tablet-mfr-line">
                            ${m.manufacturer ? `<span>${escapeHtml(m.manufacturer)}</span>` : ''}
                            ${m.type         ? `<span class="tablet-type-chip">${escapeHtml(m.type)}</span>` : ''}
                        </div>
                    </div>
                </div>
                ${m.composition ? `
                <div class="tablet-info-row">
                    <span class="ti-label">Composition</span>
                    <span class="ti-value ti-composition">${escapeHtml(m.composition)}</span>
                </div>` : ''}
            </div>`;
    }

    // ── AI Medicine Report Renderer ─────────────────────────────────────────

    function renderAIReport(report) {
        const body = document.getElementById('ai-report-body');
        const badge = document.getElementById('ai-report-badge');
        if (!body) return;

        // Update badge to show LLM source
        if (badge && report && report._llm_source) {
            const src = report._llm_source;
            badge.textContent = src === 'groq' ? 'Groq Cloud' : src === 'ollama' ? 'Ollama (Offline)' : 'DB Fallback';
        }

        if (!report || !report.medicine_name) {
            body.innerHTML = `
                <div class="no-text-found">
                    <div class="empty-icon" style="font-size:2rem;opacity:0.4;">—</div>
                    <p>AI analysis unavailable. Please try again.</p>
                </div>`;
            return;
        }

        const r = report;

        // Clean SVG icons (16x16, currentColor)
        const icons = {
            composition: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6"/><path d="M8 5v6M5 8h6"/></svg>',
            purpose:     '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 2v12M2 8l6-6 6 6"/></svg>',
            dosage:      '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="2" width="10" height="12" rx="2"/><path d="M6 6h4M6 9h2"/></svg>',
            sideeffects: '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 3l5.5 9.5H2.5L8 3z"/><path d="M8 7v2.5M8 11v.5"/></svg>',
            storage:     '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="4" width="12" height="10" rx="1.5"/><path d="M5 4V2.5a1.5 1.5 0 013 0V4M10 8h.01"/></svg>',
            warnings:    '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="6"/><path d="M8 5v4M8 11v.5"/></svg>',
        };

        const infoRow = (iconSvg, label, value) => {
            if (!value || value === 'N/A') return '';
            return `
                <div class="ai-info-row">
                    <span class="ai-info-icon">${iconSvg}</span>
                    <div class="ai-info-content">
                        <span class="ai-info-label">${label}</span>
                        <span class="ai-info-value">${escapeHtml(value)}</span>
                    </div>
                </div>`;
        };

        body.innerHTML = `
            <div class="ai-report-card">
                <div class="ai-medicine-hero">
                    <div>
                        <div class="ai-medicine-name">${escapeHtml(r.medicine_name)}</div>
                        ${r.confidence_note ? `<div class="ai-confidence-note">${escapeHtml(r.confidence_note)}</div>` : ''}
                    </div>
                </div>

                ${r.summary ? `
                <div class="ai-summary-block">
                    <p>${escapeHtml(r.summary)}</p>
                </div>` : ''}

                <div class="ai-info-rows">
                    ${infoRow(icons.composition,  'Composition',  r.composition)}
                    ${infoRow(icons.purpose,      'Purpose',      r.purpose)}
                    ${infoRow(icons.dosage,       'Dosage',       r.dosage)}
                    ${infoRow(icons.sideeffects,  'Side Effects', r.side_effects)}
                    ${infoRow(icons.storage,      'Storage',      r.storage)}
                    ${infoRow(icons.warnings,     'Warnings',     r.warnings)}
                </div>
            </div>`;
    }

    // ============ Pipeline Tabs ============

    function setupPipelineTabs() {
        const tabs = document.querySelectorAll('.pipeline-tab');
        tabs.forEach(tab => {
            tab.addEventListener('click', () => {
                tabs.forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                showPipelineStep(tab.dataset.step);
            });
        });
    }

    function showPipelineStep(step) {
        const img = document.getElementById('pipeline-image');
        if (processingSteps && processingSteps[step]) {
            img.src = `data:image/jpeg;base64,${processingSteps[step]}`;
        }
    }

    // ============ Error Handling ============

    function showError(message) {
        if (window._loadingInterval) clearInterval(window._loadingInterval);

        loadingSection.style.display = 'none';
        resultsSection.style.display = 'none';
        uploadSection.style.display = 'none';

        errorMessage.textContent = message;
        errorSection.style.display = 'block';
    }

    // ============ Try Again ============

    btnTryAgain.addEventListener('click', resetUpload);
    btnErrorRetry.addEventListener('click', resetUpload);

    // ============ Utilities ============

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
});
