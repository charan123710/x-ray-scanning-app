/**
 * RadixAI PACS & Medical X-Ray Diagnostic Workstation
 * Client-side Controller & Canvas Imaging Engine
 */

document.addEventListener("DOMContentLoaded", () => {
  // Initialize Lucide icons
  if (window.lucide) {
    lucide.createIcons();
  }

  // Application State
  const state = {
    rawImageBase64: null,
    displayImageBase64: null,
    heatmapBase64: null,
    overlayBase64: null,
    metadata: {},
    analysisResult: null,

    // Viewport transform
    zoom: 1.0,
    pan: { x: 0, y: 0 },
    isDragging: false,
    dragStart: { x: 0, y: 0 },

    // Active tool: 'pan', 'measure', 'roi'
    activeTool: "pan",

    // Measurement & ROI
    measurements: [],
    currentMeasure: null,
    roiList: [],
    currentRoi: null,
    selectedFindingIndex: -1,

    // Filter controls
    filters: {
      clahe: false,
      invert: false,
      sharpen: false,
      windowCenter: 128,
      windowWidth: 256,
      pseudocolor: "NONE",
    },

    // Heatmap blend
    heatmapOpacity: 0.0,
    heatmapColormap: "JET",

    // Split compare
    splitCompare: false,
    splitPos: 0.5,
    isDraggingSplit: false,

    // Image element cache
    imgElement: new Image(),
    heatmapImgElement: new Image(),
    rawImgElement: new Image(),
  };

  // DOM Elements
  const radiographCanvas = document.getElementById("radiographCanvas");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const canvasContainer = document.getElementById("canvasContainer");
  const rCtx = radiographCanvas.getContext("2d");
  const oCtx = overlayCanvas.getContext("2d");

  const fileInput = document.getElementById("fileInput");
  const btnUpload = document.getElementById("btnUpload");
  const btnShowDicomTags = document.getElementById("btnShowDicomTags");
  const btnPrintReport = document.getElementById("btnPrintReport");
  const btnRunScan = document.getElementById("btnRunScan");
  const scannerLaser = document.getElementById("scannerLaser");

  // Tools
  const toolPan = document.getElementById("toolPan");
  const toolMeasure = document.getElementById("toolMeasure");
  const toolRoi = document.getElementById("toolRoi");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnFitScreen = document.getElementById("btnFitScreen");
  const btnSnapshot = document.getElementById("btnSnapshot");

  // HUD
  const hudZoom = document.getElementById("hudZoom");
  const hudCoords = document.getElementById("hudCoords");
  const hudIntensity = document.getElementById("hudIntensity");
  const hudDims = document.getElementById("hudDims");
  const hudCalib = document.getElementById("hudCalib");
  const sliderHeatmapOpacity = document.getElementById("sliderHeatmapOpacity");
  const valHeatmapOpacity = document.getElementById("valHeatmapOpacity");
  const selectHeatmapColor = document.getElementById("selectHeatmapColor");

  // Split Divider
  const splitDivider = document.getElementById("splitDivider");
  const toggleSplitCompare = document.getElementById("toggleSplitCompare");

  // Filters
  const sliderLevel = document.getElementById("sliderLevel");
  const sliderWidth = document.getElementById("sliderWidth");
  const valWindowLevel = document.getElementById("valWindowLevel");
  const valWindowWidth = document.getElementById("valWindowWidth");
  const toggleClahe = document.getElementById("toggleClahe");
  const toggleInvert = document.getElementById("toggleInvert");
  const toggleSharpen = document.getElementById("toggleSharpen");
  const selectColorPalette = document.getElementById("selectColorPalette");
  const btnResetFilters = document.getElementById("btnResetFilters");

  // Diagnostic Panel Elements
  const selectModality = document.getElementById("selectModality");
  const urgencyBadge = document.getElementById("urgencyBadge");
  const primaryDiagnosisTitle = document.getElementById("primaryDiagnosisTitle");
  const primaryImpressionText = document.getElementById("primaryImpressionText");
  const conditionProbList = document.getElementById("conditionProbList");
  const metricsContainer = document.getElementById("metricsContainer");
  const findingsContainer = document.getElementById("findingsContainer");
  const recommendationsList = document.getElementById("recommendationsList");
  const sampleLibraryList = document.getElementById("sampleLibraryList");

  // Modals
  const reportModal = document.getElementById("reportModal");
  const btnCloseReport = document.getElementById("btnCloseReport");
  const btnPrintModal = document.getElementById("btnPrintModal");
  const dicomModal = document.getElementById("dicomModal");
  const btnCloseDicom = document.getElementById("btnCloseDicom");
  const dicomTableBody = document.getElementById("dicomTableBody");

  // Resize canvas to container
  function resizeCanvas() {
    const rect = canvasContainer.getBoundingClientRect();
    radiographCanvas.width = rect.width;
    radiographCanvas.height = rect.height;
    overlayCanvas.width = rect.width;
    overlayCanvas.height = rect.height;
    render();
  }

  window.addEventListener("resize", resizeCanvas);

  // Fit image to screen
  function fitToScreen() {
    if (!state.imgElement.width || !state.imgElement.height) return;
    const cw = radiographCanvas.width;
    const ch = radiographCanvas.height;
    const iw = state.imgElement.width;
    const ih = state.imgElement.height;

    const scale = Math.min((cw * 0.88) / iw, (ch * 0.88) / ih, 1.0);
    state.zoom = scale;
    state.pan.x = (cw - iw * scale) / 2;
    state.pan.y = (ch - ih * scale) / 2;
    updateHudZoom();
    render();
  }

  function updateHudZoom() {
    hudZoom.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  // Coordinate transforms
  function screenToImage(sx, sy) {
    const ix = (sx - state.pan.x) / state.zoom;
    const iy = (sy - state.pan.y) / state.zoom;
    return { x: ix, y: iy };
  }

  function imageToScreen(ix, iy) {
    const sx = ix * state.zoom + state.pan.x;
    const sy = iy * state.zoom + state.pan.y;
    return { x: sx, y: sy };
  }

  // Main Render Loop
  function render() {
    const cw = radiographCanvas.width;
    const ch = radiographCanvas.height;
    rCtx.clearRect(0, 0, cw, ch);
    oCtx.clearRect(0, 0, cw, ch);

    if (!state.imgElement.src || !state.imgElement.complete) return;

    const iw = state.imgElement.width;
    const ih = state.imgElement.height;
    const dw = iw * state.zoom;
    const dh = ih * state.zoom;
    const dx = state.pan.x;
    const dy = state.pan.y;

    // 1. Draw Radiograph (or Split Compare)
    if (state.splitCompare && state.rawImgElement.complete) {
      const splitPx = cw * state.splitPos;

      // Left side: Raw original radiograph
      rCtx.save();
      rCtx.beginPath();
      rCtx.rect(0, 0, splitPx, ch);
      rCtx.clip();
      rCtx.drawImage(state.rawImgElement, dx, dy, dw, dh);
      // Label original
      rCtx.font = "bold 12px monospace";
      rCtx.fillStyle = "rgba(255, 255, 255, 0.7)";
      rCtx.fillText("ORIGINAL RADIOGRAPH", 20, 40);
      rCtx.restore();

      // Right side: Filtered / Enhanced / Heatmap radiograph
      rCtx.save();
      rCtx.beginPath();
      rCtx.rect(splitPx, 0, cw - splitPx, ch);
      rCtx.clip();
      rCtx.drawImage(state.imgElement, dx, dy, dw, dh);

      // Blend Heatmap on right side if opacity > 0
      if (state.heatmapOpacity > 0 && state.heatmapImgElement.complete) {
        rCtx.globalAlpha = state.heatmapOpacity;
        rCtx.drawImage(state.heatmapImgElement, dx, dy, dw, dh);
        rCtx.globalAlpha = 1.0;
      }
      rCtx.font = "bold 12px monospace";
      rCtx.fillStyle = "#06b6d4";
      rCtx.fillText("ENHANCED + AI OVERLAY", splitPx + 20, 40);
      rCtx.restore();

      // Position Split Divider
      splitDivider.style.display = "block";
      splitDivider.style.left = `${splitPx}px`;
    } else {
      splitDivider.style.display = "none";
      // Draw Base Filtered Image
      rCtx.drawImage(state.imgElement, dx, dy, dw, dh);

      // Blend AI Attention Heatmap
      if (state.heatmapOpacity > 0 && state.heatmapImgElement.complete) {
        rCtx.save();
        rCtx.globalAlpha = state.heatmapOpacity;
        rCtx.drawImage(state.heatmapImgElement, dx, dy, dw, dh);
        rCtx.restore();
      }
    }

    // 2. Render Overlays (Bounding boxes, Measurements, ROIs)
    renderAnnotations();
  }

  function renderAnnotations() {
    const spacing = state.metadata.pixel_spacing || [0.15, 0.15];
    const mmPerPixel = spacing[0];

    // Draw AI Bounding Boxes from Analysis
    if (state.analysisResult && state.analysisResult.bounding_boxes) {
      state.analysisResult.bounding_boxes.forEach((box, idx) => {
        const isSelected = idx === state.selectedFindingIndex;
        const p1 = imageToScreen(box.x, box.y);
        const bw = box.w * state.zoom;
        const bh = box.h * state.zoom;

        oCtx.save();
        oCtx.strokeStyle = isSelected ? "#38bdf8" : box.color || "#ef4444";
        oCtx.lineWidth = isSelected ? 3 : 2;
        oCtx.setLineDash(isSelected ? [6, 4] : []);

        // Box rectangle
        oCtx.strokeRect(p1.x, p1.y, bw, bh);

        // Corner accents
        const cornerLen = 12;
        oCtx.lineWidth = 3;
        oCtx.setLineDash([]);
        // Top-left
        oCtx.beginPath();
        oCtx.moveTo(p1.x, p1.y + cornerLen);
        oCtx.lineTo(p1.x, p1.y);
        oCtx.lineTo(p1.x + cornerLen, p1.y);
        // Top-right
        oCtx.moveTo(p1.x + bw - cornerLen, p1.y);
        oCtx.lineTo(p1.x + bw, p1.y);
        oCtx.lineTo(p1.x + bw, p1.y + cornerLen);
        // Bottom-left
        oCtx.moveTo(p1.x, p1.y + bh - cornerLen);
        oCtx.lineTo(p1.x, p1.y + bh);
        oCtx.lineTo(p1.x + cornerLen, p1.y + bh);
        // Bottom-right
        oCtx.moveTo(p1.x + bw - cornerLen, p1.y + bh);
        oCtx.lineTo(p1.x + bw, p1.y + bh);
        oCtx.lineTo(p1.x + bw, p1.y + bh - cornerLen);
        oCtx.stroke();

        // Label Badge
        const labelText = `${box.label} (${box.confidence.toFixed(1)}%)`;
        oCtx.font = "bold 11px monospace";
        const textWidth = oCtx.measureText(labelText).width;
        oCtx.fillStyle = "rgba(13, 17, 23, 0.9)";
        oCtx.fillRect(p1.x, p1.y - 20, textWidth + 12, 18);
        oCtx.strokeStyle = box.color || "#ef4444";
        oCtx.lineWidth = 1;
        oCtx.strokeRect(p1.x, p1.y - 20, textWidth + 12, 18);

        oCtx.fillStyle = "#ffffff";
        oCtx.fillText(labelText, p1.x + 6, p1.y - 7);
        oCtx.restore();
      });
    }

    // Draw Completed Measurements (Calipers)
    state.measurements.forEach((m) => {
      drawCaliper(m.start, m.end, mmPerPixel);
    });

    // Draw Active Measurement in progress
    if (state.currentMeasure) {
      drawCaliper(state.currentMeasure.start, state.currentMeasure.end, mmPerPixel, true);
    }

    // Draw Completed User ROIs
    state.roiList.forEach((roi) => {
      const p1 = imageToScreen(roi.x, roi.y);
      const rw = roi.w * state.zoom;
      const rh = roi.h * state.zoom;
      oCtx.save();
      oCtx.strokeStyle = "#10b981";
      oCtx.lineWidth = 2;
      oCtx.setLineDash([4, 4]);
      oCtx.strokeRect(p1.x, p1.y, rw, rh);
      oCtx.fillStyle = "rgba(16, 185, 129, 0.12)";
      oCtx.fillRect(p1.x, p1.y, rw, rh);
      oCtx.restore();
    });

    // Draw Active User ROI
    if (state.currentRoi) {
      const p1 = imageToScreen(state.currentRoi.x, state.currentRoi.y);
      const rw = state.currentRoi.w * state.zoom;
      const rh = state.currentRoi.h * state.zoom;
      oCtx.save();
      oCtx.strokeStyle = "#10b981";
      oCtx.lineWidth = 2;
      oCtx.strokeRect(p1.x, p1.y, rw, rh);
      oCtx.restore();
    }
  }

  function drawCaliper(imgStart, imgEnd, mmPerPixel, isActive = false) {
    const p1 = imageToScreen(imgStart.x, imgStart.y);
    const p2 = imageToScreen(imgEnd.x, imgEnd.y);

    const dx = imgEnd.x - imgStart.x;
    const dy = imgEnd.y - imgStart.y;
    const pixelDist = Math.sqrt(dx * dx + dy * dy);
    const mmDist = (pixelDist * mmPerPixel).toFixed(1);

    oCtx.save();
    oCtx.strokeStyle = isActive ? "#38bdf8" : "#fbbf24";
    oCtx.lineWidth = 2;

    // Measurement line
    oCtx.beginPath();
    oCtx.moveTo(p1.x, p1.y);
    oCtx.lineTo(p2.x, p2.y);
    oCtx.stroke();

    // Cross tick marks at endpoints
    const tickLen = 6;
    const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);
    const perp = angle + Math.PI / 2;

    [p1, p2].forEach((p) => {
      oCtx.beginPath();
      oCtx.moveTo(p.x + Math.cos(perp) * tickLen, p.y + Math.sin(perp) * tickLen);
      oCtx.lineTo(p.x - Math.cos(perp) * tickLen, p.y - Math.sin(perp) * tickLen);
      oCtx.stroke();
    });

    // Distance Label tag at midpoint
    const midX = (p1.x + p2.x) / 2;
    const midY = (p1.y + p2.y) / 2;
    const text = `${mmDist} mm (${Math.round(pixelDist)} px)`;
    oCtx.font = "bold 11px monospace";
    const textWidth = oCtx.measureText(text).width;

    oCtx.fillStyle = "rgba(13, 17, 23, 0.9)";
    oCtx.fillRect(midX - textWidth / 2 - 4, midY - 18, textWidth + 8, 16);
    oCtx.strokeStyle = isActive ? "#38bdf8" : "#fbbf24";
    oCtx.lineWidth = 1;
    oCtx.strokeRect(midX - textWidth / 2 - 4, midY - 18, textWidth + 8, 16);

    oCtx.fillStyle = "#ffffff";
    oCtx.fillText(text, midX - textWidth / 2, midY - 6);
    oCtx.restore();
  }

  // Mouse Interaction Handlers
  canvasContainer.addEventListener("mousedown", (e) => {
    const rect = canvasContainer.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // Check if dragging split divider
    if (state.splitCompare) {
      const splitPx = radiographCanvas.width * state.splitPos;
      if (Math.abs(mx - splitPx) < 18) {
        state.isDraggingSplit = true;
        return;
      }
    }

    if (state.activeTool === "pan") {
      state.isDragging = true;
      state.dragStart.x = mx - state.pan.x;
      state.dragStart.y = my - state.pan.y;
    } else if (state.activeTool === "measure") {
      const imgPos = screenToImage(mx, my);
      state.currentMeasure = { start: imgPos, end: imgPos };
    } else if (state.activeTool === "roi") {
      const imgPos = screenToImage(mx, my);
      state.currentRoi = { x: imgPos.x, y: imgPos.y, w: 0, h: 0, startX: imgPos.x, startY: imgPos.y };
    }
  });

  window.addEventListener("mousemove", (e) => {
    const rect = canvasContainer.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // Update coordinates & estimated intensity in HUD
    if (mx >= 0 && mx <= rect.width && my >= 0 && my <= rect.height) {
      const imgPos = screenToImage(mx, my);
      const ix = Math.round(imgPos.x);
      const iy = Math.round(imgPos.y);
      hudCoords.textContent = `${ix}, ${iy}`;

      // Sample pixel HU / Grayscale
      try {
        const p = rCtx.getImageData(mx, my, 1, 1).data;
        const hu = Math.round((p[0] + p[1] + p[2]) / 3);
        hudIntensity.textContent = `${hu}`;
      } catch (err) {}
    }

    // Dragging Split Compare Divider
    if (state.isDraggingSplit) {
      state.splitPos = Math.max(0.05, Math.min(0.95, mx / rect.width));
      render();
      return;
    }

    // Pan
    if (state.isDragging && state.activeTool === "pan") {
      state.pan.x = mx - state.dragStart.x;
      state.pan.y = my - state.dragStart.y;
      render();
    }
    // Measure
    else if (state.currentMeasure && state.activeTool === "measure") {
      state.currentMeasure.end = screenToImage(mx, my);
      render();
    }
    // ROI
    else if (state.currentRoi && state.activeTool === "roi") {
      const cur = screenToImage(mx, my);
      state.currentRoi.x = Math.min(state.currentRoi.startX, cur.x);
      state.currentRoi.y = Math.min(state.currentRoi.startY, cur.y);
      state.currentRoi.w = Math.abs(cur.x - state.currentRoi.startX);
      state.currentRoi.h = Math.abs(cur.y - state.currentRoi.startY);
      render();
    }
  });

  window.addEventListener("mouseup", () => {
    state.isDragging = false;
    state.isDraggingSplit = false;

    if (state.currentMeasure) {
      const dx = state.currentMeasure.end.x - state.currentMeasure.start.x;
      const dy = state.currentMeasure.end.y - state.currentMeasure.start.y;
      if (Math.hypot(dx, dy) > 4) {
        state.measurements.push(state.currentMeasure);
      }
      state.currentMeasure = null;
      render();
    }

    if (state.currentRoi) {
      if (state.currentRoi.w > 5 && state.currentRoi.h > 5) {
        state.roiList.push({
          x: state.currentRoi.x,
          y: state.currentRoi.y,
          w: state.currentRoi.w,
          h: state.currentRoi.h,
        });
      }
      state.currentRoi = null;
      render();
    }
  });

  // Wheel Zoom (Centered on Cursor)
  canvasContainer.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvasContainer.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      const newZoom = Math.max(0.15, Math.min(6.0, state.zoom * zoomFactor));

      // Zoom towards mouse
      state.pan.x = mx - (mx - state.pan.x) * (newZoom / state.zoom);
      state.pan.y = my - (my - state.pan.y) * (newZoom / state.zoom);
      state.zoom = newZoom;

      updateHudZoom();
      render();
    },
    { passive: false }
  );

  // Tool Switching
  function setActiveTool(tool) {
    state.activeTool = tool;
    toolPan.classList.toggle("active", tool === "pan");
    toolMeasure.classList.toggle("active", tool === "measure");
    toolRoi.classList.toggle("active", tool === "roi");

    canvasContainer.style.cursor = tool === "pan" ? "grab" : "crosshair";
  }

  toolPan.addEventListener("click", () => setActiveTool("pan"));
  toolMeasure.addEventListener("click", () => setActiveTool("measure"));
  toolRoi.addEventListener("click", () => setActiveTool("roi"));

  btnZoomIn.addEventListener("click", () => {
    state.zoom = Math.min(6.0, state.zoom * 1.25);
    updateHudZoom();
    render();
  });

  btnZoomOut.addEventListener("click", () => {
    state.zoom = Math.max(0.15, state.zoom * 0.8);
    updateHudZoom();
    render();
  });

  btnFitScreen.addEventListener("click", fitToScreen);

  // Snapshot / Export PNG
  btnSnapshot.addEventListener("click", () => {
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = radiographCanvas.width;
    tempCanvas.height = radiographCanvas.height;
    const tCtx = tempCanvas.getContext("2d");
    tCtx.drawImage(radiographCanvas, 0, 0);
    tCtx.drawImage(overlayCanvas, 0, 0);

    const link = document.createElement("a");
    link.download = `radixai_export_${Date.now()}.png`;
    link.href = tempCanvas.toDataURL("image/png");
    link.click();
  });

  // Heatmap Opacity Slider
  sliderHeatmapOpacity.addEventListener("input", (e) => {
    state.heatmapOpacity = parseFloat(e.target.value) / 100.0;
    valHeatmapOpacity.textContent = `${e.target.value}%`;
    render();
  });

  // Heatmap Colormap Change
  selectHeatmapColor.addEventListener("change", (e) => {
    state.heatmapColormap = e.target.value;
    if (state.analysisResult) {
      triggerScan(true); // Re-run heatmap generation with chosen colormap
    }
  });

  // Split Compare Toggle
  toggleSplitCompare.addEventListener("click", () => {
    state.splitCompare = !state.splitCompare;
    toggleSplitCompare.classList.toggle("active", state.splitCompare);
    render();
  });

  // Filter Sliders & Toggles
  let filterDebounceTimer = null;
  function scheduleFilterUpdate() {
    clearTimeout(filterDebounceTimer);
    filterDebounceTimer = setTimeout(applyFiltersOnServer, 150);
  }

  sliderLevel.addEventListener("input", (e) => {
    state.filters.windowCenter = parseInt(e.target.value);
    valWindowLevel.textContent = e.target.value;
    scheduleFilterUpdate();
  });

  sliderWidth.addEventListener("input", (e) => {
    state.filters.windowWidth = parseInt(e.target.value);
    valWindowWidth.textContent = e.target.value;
    scheduleFilterUpdate();
  });

  toggleClahe.addEventListener("click", () => {
    state.filters.clahe = !state.filters.clahe;
    toggleClahe.classList.toggle("active", state.filters.clahe);
    scheduleFilterUpdate();
  });

  toggleInvert.addEventListener("click", () => {
    state.filters.invert = !state.filters.invert;
    toggleInvert.classList.toggle("active", state.filters.invert);
    scheduleFilterUpdate();
  });

  toggleSharpen.addEventListener("click", () => {
    state.filters.sharpen = !state.filters.sharpen;
    toggleSharpen.classList.toggle("active", state.filters.sharpen);
    scheduleFilterUpdate();
  });

  selectColorPalette.addEventListener("change", (e) => {
    state.filters.pseudocolor = e.target.value;
    scheduleFilterUpdate();
  });

  btnResetFilters.addEventListener("click", () => {
    state.filters = {
      clahe: false,
      invert: false,
      sharpen: false,
      windowCenter: 128,
      windowWidth: 256,
      pseudocolor: "NONE",
    };
    sliderLevel.value = 128;
    sliderWidth.value = 256;
    valWindowLevel.textContent = "128";
    valWindowWidth.textContent = "256";
    toggleClahe.classList.remove("active");
    toggleInvert.classList.remove("active");
    toggleSharpen.classList.remove("active");
    selectColorPalette.value = "NONE";

    // Restore raw image
    state.displayImageBase64 = state.rawImageBase64;
    state.imgElement.src = state.rawImageBase64;
  });

  async function applyFiltersOnServer() {
    if (!state.rawImageBase64) return;
    try {
      const res = await fetch("/api/apply-filter", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: state.rawImageBase64,
          clahe: state.filters.clahe,
          clip_limit: 2.5,
          invert: state.filters.invert,
          sharpen: state.filters.sharpen,
          sharpen_strength: 1.4,
          window_center: state.filters.windowCenter,
          window_width: state.filters.windowWidth,
          pseudocolor: state.filters.pseudocolor,
        }),
      });
      const data = await res.json();
      if (data.success) {
        state.displayImageBase64 = data.image_base64;
        state.imgElement.src = data.image_base64;
      }
    } catch (err) {
      console.error("Failed to apply filters:", err);
    }
  }

  // Load and display an image payload
  function loadImagePayload(base64Data, metadata, filename = "") {
    state.rawImageBase64 = base64Data;
    state.displayImageBase64 = base64Data;
    state.metadata = metadata || {};
    state.measurements = [];
    state.roiList = [];
    state.selectedFindingIndex = -1;

    // Reset filters
    state.filters = {
      clahe: false,
      invert: false,
      sharpen: false,
      windowCenter: 128,
      windowWidth: 256,
      pseudocolor: "NONE",
    };
    toggleClahe.classList.remove("active");
    toggleInvert.classList.remove("active");
    toggleSharpen.classList.remove("active");
    selectColorPalette.value = "NONE";

    state.rawImgElement.src = base64Data;
    state.imgElement.src = base64Data;

    state.imgElement.onload = () => {
      hudDims.textContent = `${state.imgElement.width}x${state.imgElement.height}`;
      fitToScreen();
      updateMetadataDisplay(filename);
      // Auto-run AI diagnostic scan
      triggerScan();
    };
  }

  function updateMetadataDisplay(filename = "") {
    const meta = state.metadata;
    document.getElementById("metaPatientName").textContent = meta.patient_name || "Anonymous";
    document.getElementById("metaAgeSex").textContent = `${meta.patient_age || "N/A"} / ${meta.patient_sex || "U"}`;
    document.getElementById("metaModality").textContent = `${meta.modality || "CR"} (${meta.body_part || "CHEST"})`;
    document.getElementById("metaBodyPart").textContent = meta.body_part || "CHEST";
    document.getElementById("metaExposure").textContent = `${meta.kvp || "120 kVp"} • ${meta.exposure_time || "25 ms"}`;
    document.getElementById("metaStudyDate").textContent = meta.study_date || "2026-10-17";
    document.getElementById("patientBadge").textContent = `ID: ${meta.patient_id || "ANON-01"}`;

    const spacing = meta.pixel_spacing || [0.15, 0.15];
    hudCalib.textContent = `${spacing[0]} mm/px`;

    document.getElementById("footerFilename").textContent = `FILE: ${filename || "radiograph.dcm"}`;
    document.getElementById("footerModality").textContent = `MODALITY: ${meta.modality || "CR"}`;
  }

  // Trigger AI Diagnostic Scan
  async function triggerScan(silent = false) {
    if (!state.rawImageBase64) return;

    if (!silent) {
      document.body.classList.add("scanning-active");
      btnRunScan.disabled = true;
      btnRunScan.innerHTML = `<span class="inline-block animate-spin mr-2">◌</span> ANALYZING RADIOGRAPH...`;
    }

    try {
      const selectedModality = selectModality.value;
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64: state.rawImageBase64,
          metadata: state.metadata,
          modality: selectedModality,
          colormap: state.heatmapColormap,
        }),
      });

      const analysis = await res.json();
      state.analysisResult = analysis;

      // Update Heatmap layers
      if (analysis.heatmap_base64) {
        state.heatmapBase64 = analysis.heatmap_base64;
        state.heatmapImgElement.src = analysis.heatmap_base64;
        state.heatmapImgElement.onload = () => render();
      }

      // Update UI panels
      displayAnalysisResults(analysis);
    } catch (err) {
      console.error("AI Scan failed:", err);
    } finally {
      if (!silent) {
        document.body.classList.remove("scanning-active");
        btnRunScan.disabled = false;
        btnRunScan.innerHTML = `<i data-lucide="sparkles" class="w-5 h-5"></i><span>SCAN & ANALYZE AI</span>`;
        if (window.lucide) lucide.createIcons();
      }
    }
  }

  btnRunScan.addEventListener("click", () => triggerScan(false));

  function displayAnalysisResults(analysis) {
    // 1. Primary Diagnosis & Urgency
    primaryDiagnosisTitle.textContent = analysis.primary_diagnosis || "Analysis Complete";
    primaryImpressionText.textContent = analysis.impression || "Evaluation completed.";

    const urgency = analysis.urgency || "ROUTINE";
    urgencyBadge.className = "";
    if (urgency === "HIGH" || urgency === "CRITICAL") {
      urgencyBadge.className = "badge-critical";
      urgencyBadge.innerHTML = `<i data-lucide="alert-triangle" class="w-3 h-3"></i> CRITICAL / HIGH`;
    } else if (urgency === "MODERATE") {
      urgencyBadge.className = "badge-moderate";
      urgencyBadge.innerHTML = `<i data-lucide="alert-circle" class="w-3 h-3"></i> MODERATE`;
    } else {
      urgencyBadge.className = "badge-routine";
      urgencyBadge.innerHTML = `<i data-lucide="check" class="w-3 h-3"></i> ROUTINE / CLEAR`;
    }

    // 2. Probabilities list
    conditionProbList.innerHTML = "";
    (analysis.conditions || []).forEach((c) => {
      const row = document.createElement("div");
      row.className = "diag-row";

      let fillColor = "bg-slate-500";
      if (c.probability > 75) fillColor = "bg-rose-500 shadow-sm shadow-rose-500/50";
      else if (c.probability > 45) fillColor = "bg-amber-500";
      else if (c.probability > 20) fillColor = "bg-cyan-500";

      row.innerHTML = `
        <div class="diag-meta">
          <span class="text-slate-300 font-medium">${c.name}</span>
          <span class="font-mono font-bold text-slate-100">${c.probability.toFixed(1)}%</span>
        </div>
        <div class="diag-track">
          <div class="diag-fill ${fillColor}" style="width: 0%"></div>
        </div>
      `;
      conditionProbList.appendChild(row);

      // Animate progress bar fill
      setTimeout(() => {
        row.querySelector(".diag-fill").style.width = `${c.probability}%`;
      }, 50);
    });

    // 3. Clinical Metrics
    metricsContainer.innerHTML = "";
    for (const [k, v] of Object.entries(analysis.metrics || {})) {
      const item = document.createElement("div");
      item.className = "flex justify-between py-1 border-b border-slate-800/60";
      item.innerHTML = `
        <span class="text-slate-400">${k}</span>
        <span class="font-mono text-cyan-400 font-medium">${v}</span>
      `;
      metricsContainer.appendChild(item);
    }

    // 4. Findings list
    findingsContainer.innerHTML = "";
    (analysis.findings || []).forEach((f, idx) => {
      const item = document.createElement("div");
      item.className = "finding-item";
      item.textContent = f;
      item.addEventListener("click", () => {
        state.selectedFindingIndex = idx;
        render();
      });
      findingsContainer.appendChild(item);
    });

    // 5. Recommendations
    recommendationsList.innerHTML = "";
    (analysis.recommendations || []).forEach((r) => {
      const li = document.createElement("li");
      li.textContent = r;
      recommendationsList.appendChild(li);
    });

    if (window.lucide) lucide.createIcons();
    render();
  }

  // File Upload Handling
  btnUpload.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (data.success) {
        loadImagePayload(data.image_base64, data.metadata, data.filename);
      } else {
        alert(data.detail || "Failed to process image.");
      }
    } catch (err) {
      console.error("Upload error:", err);
      alert("Error uploading scan.");
    }
  });

  // Load Sample Cases Library
  async function loadSampleLibrary() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      sampleLibraryList.innerHTML = "";

      (data.samples || []).forEach((s, idx) => {
        const card = document.createElement("div");
        card.className = `sample-card ${idx === 0 ? "active" : ""}`;
        card.innerHTML = `
          <div class="flex-1">
            <div class="flex items-center justify-between mb-0.5">
              <span class="font-bold text-xs text-white">${s.title}</span>
            </div>
            <p class="text-[11px] text-slate-400 leading-snug">${s.description}</p>
          </div>
        `;

        card.addEventListener("click", () => {
          document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
          card.classList.add("active");
          loadSampleCaseById(s.id);
        });

        sampleLibraryList.appendChild(card);
      });

      // Automatically load first sample (Pneumonia Case)
      if (data.samples && data.samples.length > 0) {
        loadSampleCaseById(data.samples[0].id);
      }
    } catch (err) {
      console.error("Failed to load sample library:", err);
    }
  }

  async function loadSampleCaseById(sampleId) {
    try {
      const res = await fetch(`/api/sample/${sampleId}`);
      const data = await res.json();
      if (data.success) {
        loadImagePayload(data.image_base64, data.metadata, data.filename);
      }
    } catch (err) {
      console.error(`Error loading sample ${sampleId}:`, err);
    }
  }

  // Modals: Report PDF & DICOM Inspector
  btnPrintReport.addEventListener("click", () => {
    populateReportModal();
    reportModal.style.display = "flex";
  });

  btnCloseReport.addEventListener("click", () => {
    reportModal.style.display = "none";
  });

  btnPrintModal.addEventListener("click", () => {
    window.print();
  });

  btnShowDicomTags.addEventListener("click", () => {
    populateDicomModal();
    dicomModal.style.display = "flex";
  });

  btnCloseDicom.addEventListener("click", () => {
    dicomModal.style.display = "none";
  });

  function populateReportModal() {
    const meta = state.metadata || {};
    const analysis = state.analysisResult || {};

    document.getElementById("repPatientName").textContent = meta.patient_name || "Sarah Conner";
    document.getElementById("repPatientId").textContent = meta.patient_id || "RAD-98231";
    document.getElementById("repAgeSex").textContent = `${meta.patient_age || "48Y"} / ${meta.patient_sex || "FEMALE"}`;
    document.getElementById("repStudyDesc").textContent = meta.study_description || "CHEST PA & LATERAL";
    document.getElementById("repTechnique").textContent = `${meta.kvp || "120 kVp"}, ${meta.exposure_time || "25 ms"}, ${meta.modality || "CR"}`;

    const urgency = analysis.urgency || "ROUTINE";
    const repUrgency = document.getElementById("repUrgency");
    repUrgency.textContent = urgency === "HIGH" ? "HIGH / CRITICAL" : urgency;
    repUrgency.className = urgency === "HIGH" ? "font-bold text-red-600" : "font-bold text-emerald-600";

    document.getElementById("repImpression").textContent = analysis.impression || "No acute abnormality detected.";

    // Findings
    const findingsList = document.getElementById("repFindingsList");
    findingsList.innerHTML = "";
    (analysis.findings || []).forEach((f) => {
      const p = document.createElement("p");
      p.className = "mb-1";
      p.textContent = `• ${f}`;
      findingsList.appendChild(p);
    });

    // Metrics
    const metricsList = document.getElementById("repMetricsList");
    metricsList.innerHTML = "";
    for (const [k, v] of Object.entries(analysis.metrics || {})) {
      const div = document.createElement("div");
      div.className = "p-2 bg-slate-100 rounded border border-slate-200";
      div.innerHTML = `<span class="text-slate-500 font-semibold">${k}:</span> <span class="font-mono font-bold text-slate-800">${v}</span>`;
      metricsList.appendChild(div);
    }

    // Recommendations
    const recList = document.getElementById("repRecommendations");
    recList.innerHTML = "";
    (analysis.recommendations || []).forEach((r) => {
      const li = document.createElement("li");
      li.textContent = r;
      recList.appendChild(li);
    });
  }

  function populateDicomModal() {
    dicomTableBody.innerHTML = "";
    const meta = state.metadata || {};

    const tagDictionary = [
      { tag: "(0010, 0010)", desc: "Patient's Name (PN)", val: meta.patient_name || "Anonymous" },
      { tag: "(0010, 0020)", desc: "Patient ID (LO)", val: meta.patient_id || "N/A" },
      { tag: "(0010, 0040)", desc: "Patient's Sex (CS)", val: meta.patient_sex || "U" },
      { tag: "(0010, 1010)", desc: "Patient's Age (AS)", val: meta.patient_age || "N/A" },
      { tag: "(0008, 0060)", desc: "Modality (CS)", val: meta.modality || "CR" },
      { tag: "(0018, 0015)", desc: "Body Part Examined (CS)", val: meta.body_part || "CHEST" },
      { tag: "(0008, 1030)", desc: "Study Description (LO)", val: meta.study_description || "Digital Radiograph" },
      { tag: "(0008, 0020)", desc: "Study Date (DA)", val: meta.study_date || "20261017" },
      { tag: "(0008, 0070)", desc: "Manufacturer (LO)", val: meta.manufacturer || "Medical Imaging Corp" },
      { tag: "(0008, 0080)", desc: "Institution Name (LO)", val: meta.institution || "Metropolitan Radiology" },
      { tag: "(0018, 0060)", desc: "KVP Peak Kilovoltage (DS)", val: meta.kvp || "120" },
      { tag: "(0018, 1150)", desc: "Exposure Time in ms (IS)", val: meta.exposure_time || "25" },
      { tag: "(0018, 1151)", desc: "X-Ray Tube Current in mA (IS)", val: meta.tube_current || "200" },
      { tag: "(0028, 0030)", desc: "Pixel Spacing (DS)", val: JSON.stringify(meta.pixel_spacing || [0.15, 0.15]) },
      { tag: "(0028, 0004)", desc: "Photometric Interpretation (CS)", val: meta.photometric_interpretation || "MONOCHROME2" },
      { tag: "(0028, 1050)", desc: "Window Center (DS)", val: meta.window_center || 128 },
      { tag: "(0028, 1051)", desc: "Window Width (DS)", val: meta.window_width || 256 },
    ];

    tagDictionary.forEach((item) => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-slate-800/50";
      tr.innerHTML = `
        <td class="p-2.5 font-mono text-cyan-400">${item.tag}</td>
        <td class="p-2.5 text-slate-300">${item.desc}</td>
        <td class="p-2.5 font-mono font-medium text-slate-100">${item.val}</td>
      `;
      dicomTableBody.appendChild(tr);
    });
  }

  // Close modals on clicking backdrop
  [reportModal, dicomModal].forEach((m) => {
    m.addEventListener("click", (e) => {
      if (e.target === m) m.style.display = "none";
    });
  });

  // Initialize
  resizeCanvas();
  loadSampleLibrary();
});
