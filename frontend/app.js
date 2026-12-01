/* ETMLML305 / ML Studio — Three.js 3D WebGL + Python FastAPI Client */
(function () {
  const LOCAL_KEY = 'etmlml305_fastapi_progress_v1';

  const state = {
    curriculum: null,
    activeUnitId: 1,
    activeTab: 'sim',      // 'sim' | 'notes' | 'syllabus'
    viewMode: 'unit',      // 'unit' | 'capstone' | 'exam' | 'sandbox' | 'report'
    progress: { checked: {}, quizPassed: {}, missions: {} },
    quizFeedback: {},      // { [`u${uid}_q${qi}`]: { ok, msg, chosen } }
    simState: {
      u1: { mode: 'synthetic', seed: 1, noise: 0.30, iqrFilter: false, imputeMode: 'none', csvText: '', csvCols: [] },
      u2: { mode: 'regression', w1: 0.4, w2: -0.2, b: 0.0, showResiduals: true, k: 5, qx: 0.2, qy: 0.0, qz: 0.1, threshold: 0.50, manualTune: false },
      u3: { mode: 'kmeans', k: 3, iteration: 0, alpha: 0.0, showAxes: true, hierK: 3, segK: 5 },
      u4: { mode: 'scaling', scalerMode: 'raw', complexity: 4, folds: 5, smoteStrategy: 'none', encodingMode: 'ohe', workflowMode: 'pipeline' }
    },
    exam: { active: false, questions: [], answers: {}, submitted: false, secondsLeft: 600, timerId: null },
    capstoneInput: {
      monthlyIncome: 4500,
      overtime: true,
      yearsAtCompany: 2,
      jobSatisfaction: 2,
      workLifeBalance: 2
    }
  };

  /* -------------------- API Helpers -------------------- */
  async function apiGet(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiPost(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }

  async function syncProgressSave() {
    try {
      localStorage.setItem(LOCAL_KEY, JSON.stringify(state.progress));
      await apiPost('/api/progress', state.progress);
    } catch (_) {}
  }

  const LAB_MISSIONS = {
    1: 'Mission 01: Activate IQR Filter + Mean/Median Imputation so 0 Outliers & 0 Missing remain (σ < 1.0).',
    2: 'Mission 02: Manually tilt Regression sliders (w₁, w₂, b) without Auto-Fit to achieve R² ≥ 0.85.',
    3: 'Mission 03: Tune k-Means or Customer Segments to achieve a Silhouette Score ≥ 0.60.',
    4: 'Mission 04: Find the Bias-Variance sweet spot (Regime = OPTIMAL and CV RMSE ≤ 0.36).'
  };

  function updateMissionBanner(unitId, markCleared = false) {
    state.progress.missions = state.progress.missions || {};
    const key = `u${unitId}`;
    if (markCleared && !state.progress.missions[key]) {
      state.progress.missions[key] = true;
      syncProgressSave();
    }
    const cleared = !!state.progress.missions[key];
    const bar = document.getElementById('lab-mission-bar');
    const txt = document.getElementById('mission-text');
    const badge = document.getElementById('mission-badge');
    if (txt) txt.textContent = LAB_MISSIONS[unitId] || 'Explore the 3D Lab telemetry.';
    if (badge) badge.textContent = cleared ? 'CLEARED ✓' : 'IN PROGRESS';
    if (bar) bar.classList.toggle('cleared', cleared);
  }

  /* -------------------- Three.js 3D Engine -------------------- */
  const ThreeStudio = {
    scene: null,
    camera: null,
    renderer: null,
    worldGroup: null,
    container: null,
    spherical: { radius: 8.5, theta: 0.78, phi: 1.08 },
    dragging: false,
    dragMode: 'orbit',   // 'orbit' | 'zoom'
    activePointers: new Map(),
    lastPinchDist: null,
    prevMouse: { x: 0, y: 0 },
    autoRotate: true,
    raycaster: null,
    mouseNdc: null,
    hoverTargets: [],
    hoveredMesh: null,

    init(containerEl) {
      if (!window.THREE || this.renderer) return;
      this.container = containerEl;
      const w = containerEl.clientWidth || 760;
      const h = containerEl.clientHeight || 440;

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(0x030914);
      this.scene.fog = new THREE.FogExp2(0x030914, 0.042);

      this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 100);
      this.updateCamera();

      this.renderer = new THREE.WebGLRenderer({ antialias: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setSize(w, h);
      containerEl.insertBefore(this.renderer.domElement, containerEl.firstChild);

      // Futuristic Arc-Reactor Studio Lighting
      const hemi = new THREE.HemisphereLight(0x7ce8ff, 0x051428, 1.0);
      const keyLight = new THREE.DirectionalLight(0x00d8ff, 1.1);
      keyLight.position.set(7, 12, 8);
      const rimLight = new THREE.DirectionalLight(0xe0f7ff, 0.65);
      rimLight.position.set(-7, 4, -6);
      this.scene.add(hemi, keyLight, rimLight);

      // Holographic JARVIS Polar Floor Rings
      const floorY = -2.35;
      const polar = new THREE.PolarGridHelper(4.8, 16, 5, 64, 0x00d8ff, 0x0b3252);
      polar.position.y = floorY;
      polar.material.transparent = true;
      polar.material.opacity = 0.52;
      this.scene.add(polar);

      // Outer Arc-Reactor Ring Glow
      const ringGeo = new THREE.RingGeometry(4.78, 4.86, 72);
      ringGeo.rotateX(-Math.PI / 2);
      const ringMesh = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0x00d8ff, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }));
      ringMesh.position.y = floorY + 0.005;
      this.scene.add(ringMesh);

      // Minimalist Cyan Axis Beams
      const axMat = new THREE.LineBasicMaterial({ color: 0x00d8ff, transparent: true, opacity: 0.35 });
      [
        [[-3.8, 0, 0], [3.8, 0, 0]],
        [[0, -2.3, 0], [0, 3.3, 0]],
        [[0, 0, -3.8], [0, 0, 3.8]]
      ].forEach(([a, b]) => {
        const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...a), new THREE.Vector3(...b)]);
        this.scene.add(new THREE.Line(g, axMat));
      });

      this.worldGroup = new THREE.Group();
      this.scene.add(this.worldGroup);
      this.raycaster = new THREE.Raycaster();
      this.mouseNdc = new THREE.Vector2();

      // Pointer Orbit + 2-Finger Pinch Zoom + 1-Finger Zoom Mode + Wheel Zoom + Raycaster Hover
      const dom = this.renderer.domElement;
      dom.style.touchAction = 'none';
      const tooltip = document.getElementById('hover-hud-tooltip');

      const getPinchDist = () => {
        const pts = Array.from(this.activePointers.values());
        if (pts.length < 2) return null;
        return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      };

      const endPointer = (e) => {
        this.activePointers.delete(e.pointerId);
        this.lastPinchDist = null;
        if (this.activePointers.size === 1) {
          const rem = Array.from(this.activePointers.values())[0];
          this.prevMouse = { x: rem.x, y: rem.y };
          this.dragging = true;
        } else if (this.activePointers.size === 0) {
          this.dragging = false;
        }
      };

      dom.addEventListener('pointerdown', (e) => {
        this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this.activePointers.size === 1) {
          this.dragging = true;
          if (this.dragMode === 'orbit') this.setAutoSpin(false);
          this.prevMouse = { x: e.clientX, y: e.clientY };
          this.lastPinchDist = null;
        } else if (this.activePointers.size === 2) {
          this.dragging = false;
          this.lastPinchDist = getPinchDist();
        }
        if (tooltip) tooltip.style.display = 'none';
      });
      dom.addEventListener('pointerleave', () => {
        if (tooltip) tooltip.style.display = 'none';
        if (this.hoveredMesh) { this.hoveredMesh.scale.set(1, 1, 1); this.hoveredMesh = null; }
      });
      dom.addEventListener('pointermove', (e) => {
        if (this.dragging || this.activePointers.size > 0 || !this.raycaster || !this.hoverTargets.length) return;
        const rect = dom.getBoundingClientRect();
        this.mouseNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouseNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        this.raycaster.setFromCamera(this.mouseNdc, this.camera);
        const hits = this.raycaster.intersectObjects(this.hoverTargets, false);
        if (this.hoveredMesh) { this.hoveredMesh.scale.set(1, 1, 1); this.hoveredMesh = null; }
        if (hits.length > 0 && tooltip) {
          const hitObj = hits[0].object;
          this.hoveredMesh = hitObj;
          hitObj.scale.set(1.5, 1.5, 1.5);
          tooltip.innerHTML = hitObj.userData.hudLabel || '';
          tooltip.style.display = 'block';
          tooltip.style.left = Math.min(rect.width - 190, e.clientX - rect.left + 14) + 'px';
          tooltip.style.top = Math.max(10, e.clientY - rect.top - 14) + 'px';
        } else if (tooltip) {
          tooltip.style.display = 'none';
        }
      });
      window.addEventListener('pointerup', endPointer);
      window.addEventListener('pointercancel', endPointer);
      window.addEventListener('pointermove', (e) => {
        if (this.activePointers.has(e.pointerId)) {
          this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }
        if (this.activePointers.size === 2) {
          const dist = getPinchDist();
          if (dist !== null && this.lastPinchDist !== null) {
            this.zoomBy(-(dist - this.lastPinchDist) * 0.025);
          }
          this.lastPinchDist = dist;
          return;
        }
        if (!this.dragging || this.activePointers.size !== 1) return;
        const dx = e.clientX - this.prevMouse.x;
        const dy = e.clientY - this.prevMouse.y;
        this.prevMouse = { x: e.clientX, y: e.clientY };
        if (this.dragMode === 'zoom') {
          this.zoomBy(dy * 0.032);
        } else {
          this.spherical.theta -= dx * 0.008;
          this.spherical.phi = Math.max(0.18, Math.min(Math.PI - 0.18, this.spherical.phi - dy * 0.008));
          this.updateCamera();
        }
      });
      dom.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.zoomBy(e.deltaY * 0.005);
      }, { passive: false });

      window.addEventListener('resize', () => this.resize());
      if (window.ResizeObserver) {
        new ResizeObserver(() => this.resize()).observe(containerEl);
      }
      this.animate();
    },

    resize() {
      if (!this.renderer || !this.container) return;
      const w = this.container.clientWidth || 760;
      const h = this.container.clientHeight || 440;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    },

    setAutoSpin(on) {
      this.autoRotate = !!on;
      const btn = document.getElementById('toggle-spin-btn');
      if (btn) {
        btn.textContent = this.autoRotate ? 'Spin: On' : 'Spin: Off';
        btn.classList.toggle('active', this.autoRotate);
      }
    },

    setDragMode(mode) {
      this.dragMode = mode === 'zoom' ? 'zoom' : 'orbit';
      const btn = document.getElementById('drag-mode-btn');
      if (btn) {
        btn.textContent = this.dragMode === 'zoom' ? 'Drag: Zoom' : 'Drag: Orbit';
        btn.classList.toggle('active', this.dragMode === 'zoom');
      }
    },

    zoomBy(delta) {
      this.spherical.radius = Math.max(3.5, Math.min(18, this.spherical.radius + delta));
      this.updateCamera();
    },

    setPreset(preset) {
      if (preset === 'iso') this.spherical = { radius: 8.6, theta: 0.78, phi: 1.05 };
      else if (preset === 'top') this.spherical = { radius: 9.2, theta: 0.01, phi: 0.16 };
      else if (preset === 'side') this.spherical = { radius: 8.8, theta: 0.0, phi: 1.48 };
      document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === preset));
      this.updateCamera();
    },

    resetOrbit() {
      this.setPreset('iso');
      this.setAutoSpin(true);
    },

    updateCamera() {
      if (!this.camera) return;
      const { radius, theta, phi } = this.spherical;
      this.camera.position.set(
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi),
        radius * Math.sin(phi) * Math.cos(theta)
      );
      this.camera.lookAt(0, 0, 0);
    },

    clearWorld() {
      this.hoverTargets = [];
      this.hoveredMesh = null;
      const tip = document.getElementById('hover-hud-tooltip');
      if (tip) tip.style.display = 'none';
      if (!this.worldGroup) return;
      while (this.worldGroup.children.length > 0) {
        const obj = this.worldGroup.children[0];
        this.worldGroup.remove(obj);
      }
    },

    registerPoint(mesh, label) {
      mesh.userData.hudLabel = label;
      this.worldGroup.add(mesh);
      this.hoverTargets.push(mesh);
    },

    animate() {
      requestAnimationFrame(() => this.animate());
      if (this.autoRotate && !this.dragging) {
        this.spherical.theta += 0.0022;
        this.updateCamera();
      }
      if (this.renderer && this.scene && this.camera) {
        this.renderer.render(this.scene, this.camera);
      }
    },

    addBoxWire(xMin, xMax, yMin, yMax, zMin, zMax, color = 0x111111, opacity = 0.45) {
      const sx = Math.max(0.05, xMax - xMin);
      const sy = Math.max(0.05, yMax - yMin);
      const sz = Math.max(0.05, zMax - zMin);
      const geo = new THREE.BoxGeometry(sx, sy, sz);
      const edges = new THREE.EdgesGeometry(geo);
      const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
      line.position.set((xMin + xMax) / 2, (yMin + yMax) / 2, (zMin + zMax) / 2);
      this.worldGroup.add(line);
    }
  };

  /* -------------------- Progress Calculation -------------------- */
  function getUnitStats(unit) {
    const total = unit.topics.length + unit.lab.items.length + unit.quiz.length;
    let done = 0;
    unit.topics.forEach((_, i) => { if (state.progress.checked[`u${unit.id}_t${i}`]) done++; });
    unit.lab.items.forEach((_, i) => { if (state.progress.checked[`u${unit.id}_l${i}`]) done++; });
    unit.quiz.forEach((_, i) => { if (state.progress.quizPassed[`u${unit.id}_q${i}`]) done++; });
    const pct = total ? Math.round((done / total) * 100) : 0;
    return { done, total, pct };
  }

  function updateHeaderProgress() {
    if (!state.curriculum) return;
    const units = state.curriculum.units;
    const nav = document.getElementById('unit-track-nav');
    nav.innerHTML = units.map(u => {
      const st = getUnitStats(u);
      const active = state.viewMode === 'unit' && state.activeUnitId === u.id;
      return `
        <button class="rail-module-btn ${active ? 'active' : ''}" data-uid="${u.id}" type="button">
          <div class="rail-mod-top">
            <span>MODULE 0${u.id} · ${u.hours}H</span>
            <span>${st.pct}%</span>
          </div>
          <div class="rail-mod-title">${escapeHtml(u.title)}</div>
          <div class="rail-mini-track"><div class="rail-mini-fill" style="width:${st.pct}%"></div></div>
        </button>
      `;
    }).join('');
    nav.querySelectorAll('.rail-module-btn').forEach(btn => {
      btn.onclick = () => {
        state.viewMode = 'unit';
        state.activeUnitId = +btn.dataset.uid;
        closeMobileRail();
        renderAll();
      };
    });

    const capBtn = document.getElementById('capstone-nav-btn');
    capBtn.classList.toggle('active', state.viewMode === 'capstone');

    let totalAll = 0, doneAll = 0;
    units.forEach(u => {
      const st = getUnitStats(u);
      totalAll += st.total;
      doneAll += st.done;
    });
    const capSteps = state.curriculum.capstone.steps.length;
    totalAll += capSteps;
    for (let i = 0; i < capSteps; i++) {
      if (state.progress.checked[`cap_${i}`]) doneAll++;
    }
    const overallPct = totalAll ? Math.round((doneAll / totalAll) * 100) : 0;
    document.getElementById('global-prog-fill').style.width = `${overallPct}%`;
    document.getElementById('global-prog-pct').textContent = `${overallPct}%`;
  }

  function closeMobileRail() {
    document.getElementById('module-rail')?.classList.remove('open');
    document.getElementById('rail-backdrop')?.classList.remove('open');
  }

  /* -------------------- Render Unit View -------------------- */
  function renderUnitHeader(unit) {
    const st = getUnitStats(unit);
    document.getElementById('unit-meta-left').textContent = `MODULE 0${unit.id} · ${unit.hours} HOURS · ${unit.cos}`;
    document.getElementById('unit-meta-right').textContent = `${st.pct}% COMPLETE (${st.done}/${st.total})`;
    document.getElementById('unit-title').textContent = unit.title;
    document.getElementById('unit-subtitle').textContent = unit.subtitle;

    document.querySelectorAll('.switch-tab').forEach(tab => {
      tab.classList.toggle('active', tab.dataset.tab === state.activeTab);
    });

    document.getElementById('tab-sim').style.display = state.activeTab === 'sim' ? 'flex' : 'none';
    document.getElementById('tab-notes').style.display = state.activeTab === 'notes' ? 'grid' : 'none';
    document.getElementById('tab-syllabus').style.display = state.activeTab === 'syllabus' ? 'grid' : 'none';
  }

  /* -------------------- Tab 01: 3D Simulations + FastAPI -------------------- */
  async function renderSimulationTab(unit) {
    document.getElementById('viewport-label').textContent = unit.simMeta.viewportLabel;
    document.getElementById('viewport-legend-title').textContent = unit.simMeta.legendTitle;
    document.getElementById('viewport-legend-body').textContent = unit.simMeta.legendBody;
    document.getElementById('sim-panel-title').textContent = unit.simMeta.panelTitle;

    updateMissionBanner(unit.id, false);
    const captions = {
      1: state.simState.u1.mode === 'csv'
        ? 'Inspect your uploaded CSV dataset in 3D: pick any 3 numeric columns and clean outliers or missing values.'
        : 'Toggle IQR Filtering & Mean/Median imputation to clean outliers and missing cells. Hover points to inspect!',
      2: state.simState.u2.mode === 'regression'
        ? 'Adjust weights or click Auto-Fit OLS to tilt the translucent hyperplane through the 3D points.'
        : state.simState.u2.mode === 'knn'
        ? 'Move the Query cube (X, Y, Z) and adjust k to watch neighbor rays and Leave-One-Out scores update.'
        : 'Slide the Logistic probability threshold to watch the 3D Sigmoid S-surface classify points and adjust Precision/Recall.',
      3: state.simState.u3.mode === 'kmeans'
        ? 'Step through k-Means iterations to watch wireframe centroids settle at cluster centers.'
        : state.simState.u3.mode === 'pca'
        ? 'Slide α from 0% to 100% to flatten the 3D point cloud onto its top 2 Principal Components.'
        : state.simState.u3.mode === 'hierarchical'
        ? 'Adjust Ward Hierarchical Clusters (K) to watch the Dendrogram cut-line split/merge clusters live.'
        : 'Segment 100 retail customers by Income, Spending Score & Recency to discover actionable marketing personas.',
      4: state.simState.u4.mode === 'scaling'
        ? 'Switch between Raw, MinMax, and StandardScaler to reshape the 3D bounding box.'
        : state.simState.u4.mode === 'bv'
        ? 'Slide Polynomial Complexity across the 3D error valley to balance Bias² and Variance.'
        : state.simState.u4.mode === 'smote'
        ? 'Compare Raw 90:10 skew against SMOTE synthetic interpolation and Class Weighting to recover Minority Recall.'
        : 'Inspect One-Hot vs Label Encoding matrices and compare Safe sklearn.Pipeline against Leaky pre-split scaling.'
    };
    const capEl = document.getElementById('viewport-caption');
    if (capEl) capEl.textContent = captions[unit.id] || 'Drag to orbit · Scroll to zoom';

    const container = document.getElementById('three-container');
    ThreeStudio.init(container);
    ThreeStudio.resize();

    const ctrlEl = document.getElementById('sim-controls');
    const metricsEl = document.getElementById('sim-metrics');
    const extraEl = document.getElementById('sim-extra-widget');
    const statusTag = document.getElementById('sim-status-tag');
    extraEl.innerHTML = '';

    if (unit.id === 1) {
      const s = state.simState.u1;
      const u1Toggle = `
        <div class="seg-btn-group">
          <button class="seg-opt-btn ${s.mode === 'synthetic' ? 'active' : ''}" data-u1m="synthetic" type="button">Synthetic Explorer</button>
          <button class="seg-opt-btn ${s.mode === 'csv' ? 'active' : ''}" data-u1m="csv" type="button">Upload CSV Dataset</button>
        </div>
      `;

      const renderU1Scene = (data, colNames = ['X', 'Y', 'Z']) => {
        statusTag.textContent = data.statusTag;
        metricsEl.innerHTML = `
          <div class="metric-box"><div class="metric-lbl">Valid Samples</div><div class="metric-val">${data.metrics.sampleCount}</div></div>
          <div class="metric-box"><div class="metric-lbl">Mean / Median</div><div class="metric-val">${data.metrics.mean} / ${data.metrics.median}</div></div>
          <div class="metric-box"><div class="metric-lbl">Std Dev (σ)</div><div class="metric-val">${data.metrics.stdDev}</div></div>
          <div class="metric-box"><div class="metric-lbl">Outliers / Missing</div><div class="metric-val">${data.metrics.outliersRemaining} / ${data.metrics.missingRemaining}</div></div>
        `;
        if (data.metrics.outliersRemaining === 0 && data.metrics.missingRemaining === 0 && Number(data.metrics.stdDev) < 1.0) {
          updateMissionBanner(1, true);
        }
        ThreeStudio.clearWorld();
        const f = data.fence;
        ThreeStudio.addBoxWire(f.xMin, f.xMax, f.yMin, f.yMax, f.zMin, f.zMax, 0x00d8ff, 0.55);
        data.points.forEach((p, idx) => {
          if (p.excluded) return;
          let mesh;
          if (p.kind === 'outlier') {
            mesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.16), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
          } else if (p.kind === 'missing') {
            mesh = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, 0.18), new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true }));
          } else if (p.kind === 'imputed') {
            mesh = new THREE.Mesh(new THREE.SphereGeometry(0.10, 12, 12), new THREE.MeshBasicMaterial({ color: 0xe0f7ff }));
          } else {
            mesh = new THREE.Mesh(new THREE.SphereGeometry(0.10, 12, 12), new THREE.MeshPhongMaterial({ color: 0x00d8ff, emissive: 0x004c66 }));
          }
          mesh.position.set(p.x, p.y, p.z);
          const rawTxt = p.raw ? `<br/>${colNames[0]}: ${p.raw[0]} · ${colNames[1]}: ${p.raw[1]} · ${colNames[2]}: ${p.raw[2]}` : `<br/>(${p.x}, ${p.y}, ${p.z})`;
          ThreeStudio.registerPoint(mesh, `#${idx + 1} · ${p.kind.toUpperCase()}${rawTxt}`);
        });
      };

      if (s.mode === 'synthetic') {
        ctrlEl.innerHTML = u1Toggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>IQR Outlier Filter (1.5×IQR)</span><span class="ctrl-val">${s.iqrFilter ? 'Active' : 'Off'}</span></div>
            <button id="u1-iqr-btn" class="${s.iqrFilter ? 'btn-action' : 'btn-action-outline'}" type="button">
              ${s.iqrFilter ? 'IQR Outlier Filter: Active' : 'IQR Outlier Filter: Off'}
            </button>
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Missing Value Imputation</span><span class="ctrl-val">${s.imputeMode.toUpperCase()}</span></div>
            <div class="seg-btn-group">
              ${['none', 'mean', 'median'].map(m => `<button class="seg-opt-btn ${s.imputeMode === m ? 'active' : ''}" data-imp="${m}" type="button">${m.toUpperCase()}</button>`).join('')}
            </div>
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Feature Noise Level</span><span class="ctrl-val" id="u1-noise-val">${Math.round(s.noise * 100)}%</span></div>
            <input id="u1-noise" class="mono-slider" type="range" min="0" max="1" step="0.05" value="${s.noise}" />
          </div>
          <button id="u1-regen" class="btn-action-outline" type="button">Regenerate Synthetic Dataset (Seed #${s.seed})</button>
        `;
        const updateU1 = async () => renderU1Scene(await apiPost('/api/sim/unit1/cleaning', s));
        ctrlEl.querySelector('#u1-iqr-btn').onclick = () => { s.iqrFilter = !s.iqrFilter; renderSimulationTab(unit); };
        ctrlEl.querySelectorAll('[data-imp]').forEach(b => b.onclick = () => { s.imputeMode = b.dataset.imp; renderSimulationTab(unit); });
        ctrlEl.querySelector('#u1-noise').oninput = (e) => { s.noise = +e.target.value; ctrlEl.querySelector('#u1-noise-val').textContent = Math.round(s.noise * 100) + '%'; updateU1(); };
        ctrlEl.querySelector('#u1-noise').onchange = () => renderSimulationTab(unit);
        ctrlEl.querySelector('#u1-regen').onclick = () => { s.seed++; renderSimulationTab(unit); };
        await updateU1();
      } else {
        if (!s.csvText) {
          s.csvText = [
            'area_sqft,bedrooms,age_years,price_lakhs',
            '1100,2,8,65', '1450,3,4,92', '1800,3,2,132', '950,2,12,58',
            '2200,4,1,175', '1320,3,6,85', '1600,3,,110', '4900,6,0,410',
            '1250,2,9,72', '1550,3,5,99', '1980,4,3,154', '1050,2,15,61'
          ].join('\n');
        }
        ctrlEl.innerHTML = u1Toggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Choose Local CSV File</span><span class="ctrl-val">Up to 200 rows</span></div>
            <div class="seg-btn-group">
              <input id="u1-csv-file" type="file" accept=".csv" style="font-size:11.5px;color:#7ce8ff;flex:1;" />
              <button id="u1-csv-sample" class="btn-action-outline" type="button">Load Housing Sample</button>
            </div>
          </div>
          <div id="u1-csv-cols-wrap" class="hud-col-grid"></div>
          <div class="seg-btn-group">
            <button id="u1-iqr-btn" class="${s.iqrFilter ? 'btn-action' : 'btn-action-outline'}" type="button">IQR Filter: ${s.iqrFilter ? 'On' : 'Off'}</button>
            ${['none', 'mean', 'median'].map(m => `<button class="seg-opt-btn ${s.imputeMode === m ? 'active' : ''}" data-imp="${m}" type="button">${m.toUpperCase()}</button>`).join('')}
          </div>
          <div id="u1-csv-err" style="font-size:12px;color:#FCA5A5;"></div>
        `;

        const updateCsv = async () => {
          try {
            ctrlEl.querySelector('#u1-csv-err').textContent = '';
            const data = await apiPost('/api/sim/unit1/upload-csv', {
              csvText: s.csvText, cols: s.csvCols, iqrFilter: s.iqrFilter, imputeMode: s.imputeMode
            });
            s.csvCols = data.selectedColumns;
            const colsWrap = ctrlEl.querySelector('#u1-csv-cols-wrap');
            colsWrap.innerHTML = ['X Axis', 'Y Axis', 'Z Axis'].map((lbl, ci) => `
              <div>
                <div style="font-size:10px;color:#7CE8FF;margin-bottom:3px;">${lbl}</div>
                <select class="hud-select" data-csv-ax="${ci}">
                  ${data.numericColumns.map(nc => `<option value="${escapeHtml(nc)}" ${nc === s.csvCols[ci] ? 'selected' : ''}>${escapeHtml(nc)}</option>`).join('')}
                </select>
              </div>
            `).join('');
            colsWrap.querySelectorAll('[data-csv-ax]').forEach(sel => {
              sel.onchange = () => { s.csvCols[+sel.dataset.csvAx] = sel.value; updateCsv(); };
            });
            renderU1Scene(data, data.selectedColumns);
          } catch (err) {
            ctrlEl.querySelector('#u1-csv-err').textContent = err.message || 'Invalid CSV format (need 3 numeric columns).';
          }
        };

        ctrlEl.querySelector('#u1-csv-file').onchange = (e) => {
          const file = e.target.files[0];
          if (!file) return;
          const reader = new FileReader();
          reader.onload = () => { s.csvText = String(reader.result || ''); s.csvCols = []; updateCsv(); };
          reader.readAsText(file);
        };
        ctrlEl.querySelector('#u1-csv-sample').onclick = () => {
          s.csvText = ''; s.csvCols = []; renderSimulationTab(unit);
        };
        ctrlEl.querySelector('#u1-iqr-btn').onclick = () => { s.iqrFilter = !s.iqrFilter; renderSimulationTab(unit); };
        ctrlEl.querySelectorAll('[data-imp]').forEach(b => b.onclick = () => { s.imputeMode = b.dataset.imp; renderSimulationTab(unit); });
        await updateCsv();
      }

      ctrlEl.querySelectorAll('[data-u1m]').forEach(b => {
        b.onclick = () => { s.mode = b.dataset.u1m; renderSimulationTab(unit); };
      });
    } else if (unit.id === 2) {
      const s = state.simState.u2;
      const modeToggle = `
        <div class="seg-btn-group">
          <button class="seg-opt-btn ${s.mode === 'regression' ? 'active' : ''}" data-u2m="regression" type="button">Linear Reg</button>
          <button class="seg-opt-btn ${s.mode === 'knn' ? 'active' : ''}" data-u2m="knn" type="button">k-NN</button>
          <button class="seg-opt-btn ${s.mode === 'logistic' ? 'active' : ''}" data-u2m="logistic" type="button">Logistic Reg</button>
        </div>
      `;

      if (s.mode === 'regression') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Weight w₁</span><span class="ctrl-val" id="u2-w1v">${s.w1.toFixed(2)}</span></div>
            <input id="u2-w1" class="mono-slider" type="range" min="-1" max="1" step="0.05" value="${s.w1}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Weight w₂</span><span class="ctrl-val" id="u2-w2v">${s.w2.toFixed(2)}</span></div>
            <input id="u2-w2" class="mono-slider" type="range" min="-1" max="1" step="0.05" value="${s.w2}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Bias b</span><span class="ctrl-val" id="u2-bv">${s.b.toFixed(2)}</span></div>
            <input id="u2-b" class="mono-slider" type="range" min="-2" max="2" step="0.05" value="${s.b}" />
          </div>
          <div class="seg-btn-group">
            <button id="u2-res-btn" class="btn-action-outline" type="button">Residuals: ${s.showResiduals ? 'On' : 'Off'}</button>
            <button id="u2-ols-btn" class="btn-action" type="button">Auto-Fit OLS (Scikit-learn)</button>
          </div>
        `;

        const updateReg = async (autoFit = false) => {
          const data = await apiPost('/api/sim/unit2/regression', { w1: s.w1, w2: s.w2, b: s.b, autoFit });
          if (autoFit) {
            s.w1 = data.w1; s.w2 = data.w2; s.b = data.b;
            ctrlEl.querySelector('#u2-w1').value = s.w1;
            ctrlEl.querySelector('#u2-w2').value = s.w2;
            ctrlEl.querySelector('#u2-b').value = s.b;
          }
          ctrlEl.querySelector('#u2-w1v').textContent = s.w1.toFixed(2);
          ctrlEl.querySelector('#u2-w2v').textContent = s.w2.toFixed(2);
          ctrlEl.querySelector('#u2-bv').textContent = s.b.toFixed(2);
          statusTag.textContent = data.statusTag;
          if (!autoFit && s.manualTune && Number(data.metrics.r2) >= 0.85) {
            updateMissionBanner(2, true);
          }

          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">RMSE</div><div class="metric-val">${data.metrics.rmse}</div></div>
            <div class="metric-box"><div class="metric-lbl">MAE</div><div class="metric-val">${data.metrics.mae}</div></div>
            <div class="metric-box"><div class="metric-lbl">R² Score</div><div class="metric-val">${data.metrics.r2}</div></div>
            <div class="metric-box"><div class="metric-lbl">Hyperplane</div><div class="metric-val" style="font-size:11.5px;">${data.metrics.equation}</div></div>
          `;

          ThreeStudio.clearWorld();
          // Holographic Tech-Blue Regression Hyperplane
          const planeGeo = new THREE.PlaneGeometry(6, 6, 14, 14);
          planeGeo.rotateX(-Math.PI / 2);
          const posAttr = planeGeo.attributes.position;
          for (let i = 0; i < posAttr.count; i++) {
            const px = posAttr.getX(i), pz = posAttr.getZ(i);
            posAttr.setY(i, s.w1 * px + s.w2 * pz + s.b);
          }
          planeGeo.computeVertexNormals();
          const glassPlane = new THREE.Mesh(
            planeGeo,
            new THREE.MeshBasicMaterial({ color: 0x00d8ff, side: THREE.DoubleSide, transparent: true, opacity: 0.16 })
          );
          const wirePlane = new THREE.Mesh(
            planeGeo,
            new THREE.MeshBasicMaterial({ color: 0x00d8ff, wireframe: true, transparent: true, opacity: 0.42 })
          );
          ThreeStudio.worldGroup.add(glassPlane, wirePlane);

          data.points.forEach((p, idx) => {
            const sp = new THREE.Mesh(new THREE.SphereGeometry(0.095, 12, 12), new THREE.MeshPhongMaterial({ color: 0x7ce8ff, emissive: 0x005f80 }));
            sp.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(sp, `Sample #${idx + 1}<br/>x₁=${p.x} · x₂=${p.z}<br/>y=${p.y} · ŷ=${p.yhat}`);
            if (s.showResiduals) {
              const lineGeo = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(p.x, p.y, p.z),
                new THREE.Vector3(p.x, p.yhat, p.z)
              ]);
              ThreeStudio.worldGroup.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x00d8ff, transparent: true, opacity: 0.65 })));
            }
          });
        };

        ctrlEl.querySelector('#u2-w1').oninput = (e) => { s.w1 = +e.target.value; s.manualTune = true; updateReg(false); };
        ctrlEl.querySelector('#u2-w2').oninput = (e) => { s.w2 = +e.target.value; s.manualTune = true; updateReg(false); };
        ctrlEl.querySelector('#u2-b').oninput = (e) => { s.b = +e.target.value; s.manualTune = true; updateReg(false); };
        ctrlEl.querySelector('#u2-res-btn').onclick = () => { s.showResiduals = !s.showResiduals; renderSimulationTab(unit); };
        ctrlEl.querySelector('#u2-ols-btn').onclick = () => { s.manualTune = false; updateReg(true); };
        await updateReg(false);
      } else if (s.mode === 'knn') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Neighbors (k)</span><span class="ctrl-val" id="u2-kv">${s.k}</span></div>
            <input id="u2-k" class="mono-slider" type="range" min="1" max="15" step="2" value="${s.k}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Query X</span><span class="ctrl-val" id="u2-qxv">${s.qx.toFixed(1)}</span></div>
            <input id="u2-qx" class="mono-slider" type="range" min="-3.0" max="3.0" step="0.2" value="${s.qx}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Query Y</span><span class="ctrl-val" id="u2-qyv">${s.qy.toFixed(1)}</span></div>
            <input id="u2-qy" class="mono-slider" type="range" min="-2.2" max="2.2" step="0.2" value="${s.qy}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Query Z</span><span class="ctrl-val" id="u2-qzv">${s.qz.toFixed(1)}</span></div>
            <input id="u2-qz" class="mono-slider" type="range" min="-3.0" max="3.0" step="0.2" value="${s.qz}" />
          </div>
        `;

        const updateKnn = async () => {
          const data = await apiPost('/api/sim/unit2/knn', { k: s.k, qx: s.qx, qy: s.qy, qz: s.qz });
          statusTag.textContent = data.statusTag;
          ctrlEl.querySelector('#u2-kv').textContent = s.k;
          ctrlEl.querySelector('#u2-qxv').textContent = s.qx.toFixed(1);
          ctrlEl.querySelector('#u2-qyv').textContent = s.qy.toFixed(1);
          ctrlEl.querySelector('#u2-qzv').textContent = s.qz.toFixed(1);

          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Predicted Class</div><div class="metric-val">${data.metrics.predictedClass}</div></div>
            <div class="metric-box"><div class="metric-lbl">LOO Accuracy</div><div class="metric-val">${data.metrics.accuracy}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Precision / Recall</div><div class="metric-val">${data.metrics.precision}% / ${data.metrics.recall}%</div></div>
            <div class="metric-box"><div class="metric-lbl">F1-Score</div><div class="metric-val">${data.metrics.f1}</div></div>
          `;

          const cm = data.confusionMatrix;
          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="mono-kicker" style="margin-bottom:8px;">Confusion Matrix (Leave-One-Out, k=${s.k})</div>
              <table class="cm-table">
                <thead><tr><th></th><th>Pred 0</th><th>Pred 1</th></tr></thead>
                <tbody>
                  <tr><th>Actual 0</th><td>TN: ${cm.tn}</td><td>FP: ${cm.fp}</td></tr>
                  <tr><th>Actual 1</th><td>FN: ${cm.fn}</td><td>TP: ${cm.tp}</td></tr>
                </tbody>
              </table>
            </div>
          `;

          ThreeStudio.clearWorld();
          data.points.forEach((p, idx) => {
            const mat = p.cls === 0
              ? new THREE.MeshPhongMaterial({ color: 0x00d8ff, emissive: 0x004c66 })
              : new THREE.MeshBasicMaterial({ color: 0x7ce8ff, wireframe: true });
            const mesh = new THREE.Mesh(new THREE.SphereGeometry(p.isNeighbor ? 0.14 : 0.095, 12, 12), mat);
            mesh.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(mesh, `Sample #${idx + 1} · Class ${p.cls}<br/>${p.isNeighbor ? '★ Nearest Neighbor' : 'Training Point'}<br/>(${p.x}, ${p.y}, ${p.z})`);

            if (p.isNeighbor) {
              const lGeo = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(s.qx, s.qy, s.qz),
                new THREE.Vector3(p.x, p.y, p.z)
              ]);
              ThreeStudio.worldGroup.add(new THREE.Line(lGeo, new THREE.LineBasicMaterial({ color: 0x00f0ff })));
            }
          });
          const qCube = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.26, 0.26), new THREE.MeshBasicMaterial({ color: 0xffffff }));
          qCube.position.set(s.qx, s.qy, s.qz);
          ThreeStudio.worldGroup.add(qCube);
          const radSphere = new THREE.Mesh(new THREE.SphereGeometry(data.radius, 22, 22), new THREE.MeshBasicMaterial({ color: 0x00d8ff, wireframe: true, transparent: true, opacity: 0.22 }));
          radSphere.position.set(s.qx, s.qy, s.qz);
          ThreeStudio.worldGroup.add(radSphere);
        };

        ctrlEl.querySelector('#u2-k').oninput = (e) => { s.k = +e.target.value; updateKnn(); };
        ctrlEl.querySelector('#u2-qx').oninput = (e) => { s.qx = +e.target.value; updateKnn(); };
        ctrlEl.querySelector('#u2-qy').oninput = (e) => { s.qy = +e.target.value; updateKnn(); };
        ctrlEl.querySelector('#u2-qz').oninput = (e) => { s.qz = +e.target.value; updateKnn(); };
        await updateKnn();
      } else {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Decision Threshold P(y=1)</span><span class="ctrl-val" id="u2-thrv">${s.threshold.toFixed(2)}</span></div>
            <input id="u2-thr" class="mono-slider" type="range" min="0.10" max="0.90" step="0.05" value="${s.threshold}" />
          </div>
          <div class="extra-box" style="font-size:12px;">
            3D Sigmoid Sheet: Height = P(y=1 | x₁, x₂) ∈ (0, 1). White-ringed points mark misclassifications under the chosen threshold.
          </div>
        `;

        const updateLogistic = async () => {
          const data = await apiPost('/api/sim/unit2/logistic', { threshold: s.threshold });
          statusTag.textContent = data.statusTag;
          ctrlEl.querySelector('#u2-thrv').textContent = s.threshold.toFixed(2);
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Log-Loss</div><div class="metric-val">${data.metrics.logLoss}</div></div>
            <div class="metric-box"><div class="metric-lbl">Accuracy</div><div class="metric-val">${data.metrics.accuracy}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Precision / Recall</div><div class="metric-val">${data.metrics.precision}% / ${data.metrics.recall}%</div></div>
            <div class="metric-box"><div class="metric-lbl">F1-Score</div><div class="metric-val">${data.metrics.f1}</div></div>
          `;
          const cm = data.confusionMatrix;
          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="panel-kicker" style="margin-bottom:8px;">Confusion Matrix (Threshold = ${s.threshold.toFixed(2)})</div>
              <table class="cm-table">
                <thead><tr><th></th><th>Pred 0</th><th>Pred 1</th></tr></thead>
                <tbody>
                  <tr><th>Actual 0</th><td>TN: ${cm.tn}</td><td>FP: ${cm.fp}</td></tr>
                  <tr><th>Actual 1</th><td>FN: ${cm.fn}</td><td>TP: ${cm.tp}</td></tr>
                </tbody>
              </table>
            </div>
          `;

          ThreeStudio.clearWorld();
          const planeGeo = new THREE.PlaneGeometry(6.2, 6.2, 18, 18);
          planeGeo.rotateX(-Math.PI / 2);
          const posAttr = planeGeo.attributes.position;
          for (let i = 0; i < posAttr.count; i++) {
            const px = posAttr.getX(i), pz = posAttr.getZ(i);
            const sig = 1 / (1 + Math.exp(-(data.w1 * px + data.w2 * pz + data.b)));
            posAttr.setY(i, (sig - 0.5) * 2.2);
          }
          planeGeo.computeVertexNormals();
          ThreeStudio.worldGroup.add(
            new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({ color: 0x00d8ff, side: THREE.DoubleSide, transparent: true, opacity: 0.16 })),
            new THREE.Mesh(planeGeo, new THREE.MeshBasicMaterial({ color: 0x00d8ff, wireframe: true, transparent: true, opacity: 0.42 }))
          );

          // Threshold elevation plane
          const thrGeo = new THREE.PlaneGeometry(6.2, 6.2);
          thrGeo.rotateX(-Math.PI / 2);
          const thrMesh = new THREE.Mesh(thrGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.08 }));
          thrMesh.position.y = (s.threshold - 0.5) * 2.2;
          ThreeStudio.worldGroup.add(thrMesh);

          data.points.forEach((p, idx) => {
            const mat = p.cls === 1
              ? new THREE.MeshPhongMaterial({ color: p.correct ? 0x00d8ff : 0xffffff, emissive: 0x004c66 })
              : new THREE.MeshBasicMaterial({ color: p.correct ? 0x7ce8ff : 0xffffff, wireframe: true });
            const sp = new THREE.Mesh(new THREE.SphereGeometry(0.10, 12, 12), mat);
            sp.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(sp, `Pt #${idx + 1} · Actual ${p.cls}<br/>P(y=1)=${p.prob} · ${p.correct ? 'Correct' : 'Misclassified'}`);
          });
        };

        ctrlEl.querySelector('#u2-thr').oninput = (e) => { s.threshold = +e.target.value; updateLogistic(); };
        await updateLogistic();
      }

      ctrlEl.querySelectorAll('[data-u2m]').forEach(b => {
        b.onclick = () => { s.mode = b.dataset.u2m; renderSimulationTab(unit); };
      });
    } else if (unit.id === 3) {
      const s = state.simState.u3;
      const modeToggle = `
        <div class="seg-btn-group">
          <button class="seg-opt-btn ${s.mode === 'kmeans' ? 'active' : ''}" data-u3m="kmeans" type="button">k-Means</button>
          <button class="seg-opt-btn ${s.mode === 'pca' ? 'active' : ''}" data-u3m="pca" type="button">PCA</button>
          <button class="seg-opt-btn ${s.mode === 'hierarchical' ? 'active' : ''}" data-u3m="hierarchical" type="button">Hierarchical</button>
          <button class="seg-opt-btn ${s.mode === 'segmentation' ? 'active' : ''}" data-u3m="segmentation" type="button">Segments</button>
        </div>
      `;

      if (s.mode === 'kmeans') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Clusters (K)</span><span class="ctrl-val">K = ${s.k}</span></div>
            <input id="u3-k" class="mono-slider" type="range" min="2" max="5" step="1" value="${s.k}" />
          </div>
          <div class="seg-btn-group">
            <button id="u3-step" class="btn-action" type="button">Step Iteration</button>
            <button id="u3-conv" class="btn-action-outline" type="button">Run to Convergence</button>
            <button id="u3-rst" class="btn-action-outline" type="button">Reset</button>
          </div>
        `;

        const updateKm = async () => {
          const data = await apiPost('/api/sim/unit3/kmeans', { k: s.k, iteration: s.iteration });
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Iteration</div><div class="metric-val">${data.metrics.iteration}</div></div>
            <div class="metric-box"><div class="metric-lbl">Inertia (WCSS)</div><div class="metric-val">${data.metrics.inertia}</div></div>
            <div class="metric-box"><div class="metric-lbl">Silhouette Score</div><div class="metric-val">${data.metrics.silhouette}</div></div>
            <div class="metric-box"><div class="metric-lbl">Optimal Elbow</div><div class="metric-val">K = ${data.metrics.recommendedK}</div></div>
          `;
          if (Number(data.metrics.silhouette) >= 0.60) {
            updateMissionBanner(3, true);
          }

          // Mini SVG Elbow Curve
          const maxW = Math.max(...data.elbow.map(e => e.wcss));
          const ptsSvg = data.elbow.map((e, idx) => {
            const px = 20 + idx * 62;
            const py = 74 - (e.wcss / maxW) * 56;
            return { ...e, px, py };
          });
          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="panel-kicker" style="margin-bottom:6px;">Elbow Curve (WCSS vs K · Scikit-learn)</div>
              <svg viewBox="0 0 240 90" width="100%" height="90">
                <polyline fill="none" stroke="#00D8FF" stroke-width="2" points="${ptsSvg.map(p => `${p.px},${p.py}`).join(' ')}" />
                ${ptsSvg.map(p => `
                  <circle cx="${p.px}" cy="${p.py}" r="${p.k === s.k ? 5 : 3.5}" fill="${p.k === 3 ? '#00D8FF' : '#030914'}" stroke="#00D8FF" stroke-width="1.5" />
                  <text x="${p.px}" y="86" font-size="9" font-family="JetBrains Mono" text-anchor="middle" fill="#7CE8FF">K=${p.k}</text>
                `).join('')}
              </svg>
            </div>
          `;

          ThreeStudio.clearWorld();
          const shades = [0x00d8ff, 0x38bdf8, 0x0284c7, 0x7ce8ff, 0xe0f7ff];
          data.points.forEach(p => {
            const c = data.centroids[p.cluster];
            const mesh = new THREE.Mesh(
              new THREE.SphereGeometry(0.10, 12, 12),
              new THREE.MeshPhongMaterial({ color: shades[p.cluster % shades.length], emissive: 0x00334d })
            );
            mesh.position.set(p.x, p.y, p.z);
            ThreeStudio.worldGroup.add(mesh);

            const lGeo = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(p.x, p.y, p.z),
              new THREE.Vector3(c.x, c.y, c.z)
            ]);
            ThreeStudio.worldGroup.add(new THREE.Line(lGeo, new THREE.LineBasicMaterial({ color: 0x00d8ff, transparent: true, opacity: 0.25 })));
          });
          data.centroids.forEach(c => {
            const oct = new THREE.Mesh(new THREE.OctahedronGeometry(0.26), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
            oct.position.set(c.x, c.y, c.z);
            ThreeStudio.worldGroup.add(oct);
          });
        };

        ctrlEl.querySelector('#u3-k').oninput = (e) => { s.k = +e.target.value; s.iteration = 0; renderSimulationTab(unit); };
        ctrlEl.querySelector('#u3-step').onclick = () => { s.iteration++; updateKm(); };
        ctrlEl.querySelector('#u3-conv').onclick = () => { s.iteration = 6; updateKm(); };
        ctrlEl.querySelector('#u3-rst').onclick = () => { s.iteration = 0; updateKm(); };
        await updateKm();
      } else if (s.mode === 'pca') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>2D Subspace Projection (α)</span><span class="ctrl-val" id="u3-av">${Math.round(s.alpha * 100)}%</span></div>
            <input id="u3-alpha" class="mono-slider" type="range" min="0" max="1" step="0.05" value="${s.alpha}" />
          </div>
          <button id="u3-axes-btn" class="btn-action-outline" type="button">PC Axes: ${s.showAxes ? 'Visible' : 'Hidden'}</button>
        `;

        const updatePca = async () => {
          const data = await apiPost('/api/sim/unit3/pca', { alpha: s.alpha });
          ctrlEl.querySelector('#u3-av').textContent = Math.round(s.alpha * 100) + '%';
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">PC1 Variance</div><div class="metric-val">${data.metrics.pc1}</div></div>
            <div class="metric-box"><div class="metric-lbl">PC2 Variance</div><div class="metric-val">${data.metrics.pc2}</div></div>
            <div class="metric-box"><div class="metric-lbl">PC3 Variance</div><div class="metric-val">${data.metrics.pc3}</div></div>
            <div class="metric-box"><div class="metric-lbl">Retained (2D)</div><div class="metric-val">${data.metrics.retained2D}</div></div>
          `;

          ThreeStudio.clearWorld();
          data.points.forEach((p, idx) => {
            const sp = new THREE.Mesh(new THREE.SphereGeometry(0.09, 12, 12), new THREE.MeshPhongMaterial({ color: 0x00d8ff, emissive: 0x004c66 }));
            sp.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(sp, `PCA Point #${idx + 1}<br/>Proj: (${p.x}, ${p.y}, ${p.z})`);
            if (s.alpha > 0.05) {
              const lGeo = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(p.ox, p.oy, p.oz),
                new THREE.Vector3(p.x, p.y, p.z)
              ]);
              ThreeStudio.worldGroup.add(new THREE.Line(lGeo, new THREE.LineBasicMaterial({ color: 0x7ce8ff, transparent: true, opacity: 0.48 })));
            }
          });
          if (s.showAxes) {
            const cols = [0xffffff, 0x00d8ff, 0x0ea5e9];
            const lens = [2.8, 2.0, 1.3];
            data.axes.forEach((ax, idx) => {
              const dir = new THREE.Vector3(ax.vec[0], ax.vec[1], ax.vec[2]).normalize();
              const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), lens[idx], cols[idx], 0.25, 0.14);
              ThreeStudio.worldGroup.add(arrow);
            });
          }
        };

        ctrlEl.querySelector('#u3-alpha').oninput = (e) => { s.alpha = +e.target.value; updatePca(); };
        ctrlEl.querySelector('#u3-axes-btn').onclick = () => { s.showAxes = !s.showAxes; renderSimulationTab(unit); };
        await updatePca();
      } else if (s.mode === 'hierarchical') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Hierarchical Clusters (Ward)</span><span class="ctrl-val">K = ${s.hierK}</span></div>
            <input id="u3-hk" class="mono-slider" type="range" min="2" max="6" step="1" value="${s.hierK}" />
          </div>
          <div class="extra-box" style="font-size:12px;">
            Agglomerative Ward linkage merges closest pairs bottom-up. Move K to slide the Dendrogram cut-line!
          </div>
        `;

        const updateHier = async () => {
          const data = await apiPost('/api/sim/unit3/hierarchical', { nClusters: s.hierK });
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Clusters (K)</div><div class="metric-val">${data.metrics.clusters}</div></div>
            <div class="metric-box"><div class="metric-lbl">Linkage</div><div class="metric-val">${data.metrics.linkage}</div></div>
            <div class="metric-box"><div class="metric-lbl">Silhouette Score</div><div class="metric-val">${data.metrics.silhouette}</div></div>
            <div class="metric-box"><div class="metric-lbl">Samples</div><div class="metric-val">${data.metrics.samples}</div></div>
          `;

          // Render interactive Ward Dendrogram SVG with horizontal cut line
          const pos = Array.from({ length: 8 }, (_, i) => ({ x: 18 + i * 29, y: 84 }));
          const segs = data.merges.map(m => {
            const A = pos[m.a], B = pos[m.b];
            const my = 84 - (m.h / 6.6) * 70;
            pos.push({ x: (A.x + B.x) / 2, y: my });
            const active = m.h <= data.cutHeight;
            return `<polyline fill="none" stroke="${active ? '#00D8FF' : '#355B7A'}" stroke-width="${active ? 2 : 1.3}" points="${A.x},${A.y} ${A.x},${my} ${B.x},${my} ${B.x},${B.y}" />`;
          }).join('');
          const cutY = 84 - (data.cutHeight / 6.6) * 70;

          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="panel-kicker" style="margin-bottom:6px;">Ward Dendrogram (Cut Height = ${data.cutHeight})</div>
              <svg viewBox="0 0 240 94" width="100%" height="94">
                ${segs}
                <line x1="8" y1="${cutY}" x2="232" y2="${cutY}" stroke="#FFFFFF" stroke-width="1.6" stroke-dasharray="4 3" />
              </svg>
            </div>
          `;

          ThreeStudio.clearWorld();
          const shades = [0x00d8ff, 0x38bdf8, 0x0284c7, 0x7ce8ff, 0xe0f7ff, 0x0ea5e9];
          data.points.forEach((p, idx) => {
            const mesh = new THREE.Mesh(
              new THREE.SphereGeometry(0.105, 12, 12),
              new THREE.MeshPhongMaterial({ color: shades[p.cluster % shades.length], emissive: 0x00334d })
            );
            mesh.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(mesh, `Sample #${idx + 1} · Cluster ${p.cluster + 1}<br/>(${p.x}, ${p.y}, ${p.z})`);
          });
        };

        ctrlEl.querySelector('#u3-hk').oninput = (e) => { s.hierK = +e.target.value; renderSimulationTab(unit); };
        await updateHier();
      } else {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Customer Segments (K)</span><span class="ctrl-val" id="u3-skv">K = ${s.segK}</span></div>
            <input id="u3-sk" class="mono-slider" type="range" min="2" max="5" step="1" value="${s.segK}" />
          </div>
          <div class="extra-box" style="font-size:12px;">
            100 retail customers plotted in scaled 3D RFM space: <strong>Annual Income ($k)</strong> × <strong>Spending Score</strong> × <strong>Recency</strong>. Hover any customer node!
          </div>
        `;

        const updateSeg = async () => {
          const data = await apiPost('/api/sim/unit3/segmentation', { k: s.segK });
          ctrlEl.querySelector('#u3-skv').textContent = `K = ${s.segK}`;
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Segments</div><div class="metric-val">${data.metrics.segments}</div></div>
            <div class="metric-box"><div class="metric-lbl">Customers</div><div class="metric-val">${data.metrics.customers}</div></div>
            <div class="metric-box"><div class="metric-lbl">Silhouette</div><div class="metric-val">${data.metrics.silhouette}</div></div>
            <div class="metric-box"><div class="metric-lbl">Inertia</div><div class="metric-val">${data.metrics.inertia}</div></div>
          `;
          if (Number(data.metrics.silhouette) >= 0.60) {
            updateMissionBanner(3, true);
          }

          const profileMap = {};
          data.profiles.forEach(pr => { profileMap[pr.id - 1] = pr; });

          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="panel-kicker" style="margin-bottom:6px;">Business Personas & Marketing Actions</div>
              <table class="cm-table">
                <thead><tr><th>Seg</th><th>Persona</th><th>Cnt</th><th>Action</th></tr></thead>
                <tbody>
                  ${data.profiles.map(pr => `
                    <tr>
                      <td>C${pr.id}</td>
                      <td><strong>${escapeHtml(pr.persona)}</strong><br/><span style="font-size:10.5px;color:#9FDDF5;">$${pr.avgIncome}k · Score ${pr.avgSpend}</span></td>
                      <td>${pr.count}</td>
                      <td>${escapeHtml(pr.action)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          `;

          ThreeStudio.clearWorld();
          const shades = [0x00d8ff, 0x38bdf8, 0x22d3ee, 0x7ce8ff, 0xe0f7ff, 0x0ea5e9];
          data.points.forEach((p, idx) => {
            const prof = profileMap[p.cluster];
            const mesh = new THREE.Mesh(
              new THREE.SphereGeometry(0.105, 12, 12),
              new THREE.MeshPhongMaterial({ color: shades[p.cluster % shades.length], emissive: 0x00334d })
            );
            mesh.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(
              mesh,
              `Customer #${idx + 1} · ${prof ? prof.persona : 'Segment ' + (p.cluster + 1)}<br/>Income: $${p.inc}k · Spend: ${p.sp} · Recency: ${p.rec}d`
            );
          });
        };

        ctrlEl.querySelector('#u3-sk').oninput = (e) => { s.segK = +e.target.value; updateSeg(); };
        await updateSeg();
      }

      ctrlEl.querySelectorAll('[data-u3m]').forEach(b => {
        b.onclick = () => { s.mode = b.dataset.u3m; renderSimulationTab(unit); };
      });
    } else if (unit.id === 4) {
      const s = state.simState.u4;
      const modeToggle = `
        <div class="seg-btn-group">
          <button class="seg-opt-btn ${s.mode === 'scaling' ? 'active' : ''}" data-u4m="scaling" type="button">Scaling</button>
          <button class="seg-opt-btn ${s.mode === 'bv' ? 'active' : ''}" data-u4m="bv" type="button">Bias-Variance</button>
          <button class="seg-opt-btn ${s.mode === 'smote' ? 'active' : ''}" data-u4m="smote" type="button">SMOTE</button>
          <button class="seg-opt-btn ${s.mode === 'pipeline' ? 'active' : ''}" data-u4m="pipeline" type="button">Pipeline & Encoding</button>
        </div>
      `;

      if (s.mode === 'scaling') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Scikit-learn Scaler</span><span class="ctrl-val">${s.scalerMode.toUpperCase()}</span></div>
            <div class="seg-btn-group">
              ${[
                { id: 'raw', lbl: 'Raw Data' },
                { id: 'minmax', lbl: 'MinMax [0, 1]' },
                { id: 'standard', lbl: 'StandardScaler' }
              ].map(o => `<button class="seg-opt-btn ${s.scalerMode === o.id ? 'active' : ''}" data-sc="${o.id}" type="button">${o.lbl}</button>`).join('')}
            </div>
          </div>
          <div class="extra-box" style="font-size:12.5px;color:var(--muted);">
            Notice the wireframe bounding box: unscaled Salary ($30k–$140k) stretches X while Age (22–60) is flattened into a thin pancake!
          </div>
        `;

        const updateScaling = async () => {
          const data = await apiPost('/api/sim/unit4/scaling', { scalerMode: s.scalerMode });
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Axis Ranges</div><div class="metric-val" style="font-size:12px;">${data.metrics.axisRanges}</div></div>
            <div class="metric-box"><div class="metric-lbl">Mean Vector</div><div class="metric-val" style="font-size:12px;">${data.metrics.meanVector}</div></div>
            <div class="metric-box" style="grid-column:span 2;"><div class="metric-lbl">Feature Variance</div><div class="metric-val">${data.metrics.variance}</div></div>
          `;
          ThreeStudio.clearWorld();
          const b = data.box;
          ThreeStudio.addBoxWire(b.xMin, b.xMax, b.yMin, b.yMax, b.zMin, b.zMax, 0x00d8ff, 0.72);
          data.points.forEach(p => {
            const sp = new THREE.Mesh(new THREE.SphereGeometry(0.095, 12, 12), new THREE.MeshPhongMaterial({ color: 0x7ce8ff, emissive: 0x004c66 }));
            sp.position.set(p.x, p.y, p.z);
            ThreeStudio.worldGroup.add(sp);
          });
        };

        ctrlEl.querySelectorAll('[data-sc]').forEach(b => {
          b.onclick = () => { s.scalerMode = b.dataset.sc; renderSimulationTab(unit); };
        });
        await updateScaling();
      } else if (s.mode === 'bv') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Polynomial Complexity</span><span class="ctrl-val" id="u4-cv-val">${s.complexity} / 10</span></div>
            <input id="u4-comp" class="mono-slider" type="range" min="1" max="10" step="1" value="${s.complexity}" />
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>k-Fold Cross-Validation</span><span class="ctrl-val">${s.folds}-Fold</span></div>
            <div class="seg-btn-group">
              ${[3, 5, 10].map(f => `<button class="seg-opt-btn ${s.folds === f ? 'active' : ''}" data-kf="${f}" type="button">k = ${f}</button>`).join('')}
            </div>
          </div>
        `;

        const updateBV = async () => {
          const data = await apiPost('/api/sim/unit4/bias-variance', { complexity: s.complexity, folds: s.folds });
          ctrlEl.querySelector('#u4-cv-val').textContent = `${s.complexity} / 10`;
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Regime</div><div class="metric-val">${data.metrics.regime}</div></div>
            <div class="metric-box"><div class="metric-lbl">${s.folds}-Fold CV RMSE</div><div class="metric-val">${data.metrics.cvError}</div></div>
            <div class="metric-box"><div class="metric-lbl">Bias²</div><div class="metric-val">${data.metrics.bias2}</div></div>
            <div class="metric-box"><div class="metric-lbl">Variance</div><div class="metric-val">${data.metrics.variance}</div></div>
          `;
          if (data.metrics.regime === 'OPTIMAL' && Number(data.metrics.cvError) <= 0.36) {
            updateMissionBanner(4, true);
          }

          ThreeStudio.clearWorld();
          // 10x10 Holographic Tech-Blue error surface mesh
          const geo = new THREE.PlaneGeometry(5.5, 5.5, 9, 9);
          geo.rotateX(-Math.PI / 2);
          const pos = geo.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            const col = i % 10;
            const row = Math.floor(i / 10);
            const pt = data.surface[col * 10 + row];
            pos.setY(i, (pt ? pt.err : 1) * 1.1 - 1.2);
          }
          geo.computeVertexNormals();
          const glass = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x00d8ff, side: THREE.DoubleSide, transparent: true, opacity: 0.14 }));
          const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x00d8ff, wireframe: true, transparent: true, opacity: 0.52 }));
          ThreeStudio.worldGroup.add(glass, mesh);

          // Glowing ice-white marker sphere riding complexity valley
          const mx = ((data.marker.cx - 1) / 9 - 0.5) * 5.5;
          const mz = ((data.marker.cz - 1) / 9 - 0.5) * 5.5;
          const my = data.marker.err * 1.1 - 1.2 + 0.14;
          const ball = new THREE.Mesh(new THREE.SphereGeometry(0.20, 18, 18), new THREE.MeshBasicMaterial({ color: 0xffffff }));
          ThreeStudio.worldGroup.add(ball);
          ball.position.set(mx, my, mz);
        };

        ctrlEl.querySelector('#u4-comp').oninput = (e) => { s.complexity = +e.target.value; updateBV(); };
        ctrlEl.querySelectorAll('[data-kf]').forEach(b => { b.onclick = () => { s.folds = +b.dataset.kf; renderSimulationTab(unit); }; });
        await updateBV();
      } else if (s.mode === 'smote') {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Imbalance Strategy (90:10 Skew)</span><span class="ctrl-val">${s.smoteStrategy.toUpperCase()}</span></div>
            <div class="seg-btn-group">
              ${[
                { id: 'none', lbl: 'Raw 90:10' },
                { id: 'smote', lbl: 'SMOTE Synthetic' },
                { id: 'weights', lbl: 'Class Weights' }
              ].map(o => `<button class="seg-opt-btn ${s.smoteStrategy === o.id ? 'active' : ''}" data-sm="${o.id}" type="button">${o.lbl}</button>`).join('')}
            </div>
          </div>
          <div class="extra-box" style="font-size:12px;">
            Solid Spheres = Majority (90%) | White Octahedra = Minority (10%) | Bright Cyan Cubes = SMOTE Synthesized Points.
          </div>
        `;

        const updateSmote = async () => {
          const data = await apiPost('/api/sim/unit4/smote', { strategy: s.smoteStrategy });
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Overall Accuracy</div><div class="metric-val">${data.metrics.accuracy}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Minority Recall</div><div class="metric-val">${data.metrics.minorityRecall}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Minority Precision</div><div class="metric-val">${data.metrics.minorityPrecision}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Minority F1</div><div class="metric-val">${data.metrics.f1}</div></div>
          `;

          ThreeStudio.clearWorld();
          data.points.forEach((p, idx) => {
            let mesh;
            if (p.kind === 'majority') {
              mesh = new THREE.Mesh(new THREE.SphereGeometry(0.085, 10, 10), new THREE.MeshPhongMaterial({ color: 0x0ea5e9, emissive: 0x00263a }));
            } else if (p.kind === 'minority') {
              mesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.16), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
            } else {
              mesh = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.14, 0.14), new THREE.MeshBasicMaterial({ color: 0x00f0ff }));
            }
            mesh.position.set(p.x, p.y, p.z);
            ThreeStudio.registerPoint(mesh, `#${idx + 1} · ${p.kind.toUpperCase()}<br/>(${p.x}, ${p.y}, ${p.z})`);
          });
        };

        ctrlEl.querySelectorAll('[data-sm]').forEach(b => {
          b.onclick = () => { s.smoteStrategy = b.dataset.sm; renderSimulationTab(unit); };
        });
        await updateSmote();
      } else {
        ctrlEl.innerHTML = modeToggle + `
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Categorical Encoding Strategy</span><span class="ctrl-val">${s.encodingMode.toUpperCase()}</span></div>
            <div class="seg-btn-group">
              ${[
                { id: 'ohe', lbl: 'One-Hot (k)' },
                { id: 'ohe_drop', lbl: 'OHE (k−1)' },
                { id: 'label', lbl: 'Label Ordinal' }
              ].map(o => `<button class="seg-opt-btn ${s.encodingMode === o.id ? 'active' : ''}" data-enc="${o.id}" type="button">${o.lbl}</button>`).join('')}
            </div>
          </div>
          <div class="ctrl-row">
            <div class="ctrl-label-row"><span>Cross-Validation Workflow</span><span class="ctrl-val">${s.workflowMode === 'pipeline' ? 'ISOLATED' : 'LEAKY'}</span></div>
            <div class="seg-btn-group">
              <button class="seg-opt-btn ${s.workflowMode === 'pipeline' ? 'active' : ''}" data-wf="pipeline" type="button">Safe sklearn.Pipeline</button>
              <button class="seg-opt-btn ${s.workflowMode === 'leaky' ? 'active' : ''}" data-wf="leaky" type="button">Leaky Pre-Split Fit</button>
            </div>
          </div>
          <div id="u4-pipe-notes" class="extra-box" style="font-size:12px;"></div>
        `;

        const updatePipe = async () => {
          const data = await apiPost('/api/sim/unit4/pipeline-lab', {
            encodingMode: s.encodingMode,
            workflowMode: s.workflowMode
          });
          statusTag.textContent = data.statusTag;
          metricsEl.innerHTML = `
            <div class="metric-box"><div class="metric-lbl">Reported CV Acc</div><div class="metric-val">${data.metrics.reportedCv}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Unseen Test Acc</div><div class="metric-val">${data.metrics.unseenTest}%</div></div>
            <div class="metric-box"><div class="metric-lbl">Optimism Gap</div><div class="metric-val">${escapeHtml(data.metrics.optimismGap)}</div></div>
            <div class="metric-box"><div class="metric-lbl">Feature Columns</div><div class="metric-val">${data.metrics.colsCount}</div></div>
          `;
          ctrlEl.querySelector('#u4-pipe-notes').innerHTML = `
            <div style="margin-bottom:4px;"><strong>Encoding:</strong> ${escapeHtml(data.encodingNote)}</div>
            <div style="color:${data.isLeaky ? '#FCA5A5' : '#7CE8FF'};"><strong>Workflow:</strong> ${escapeHtml(data.workflowNote)}</div>
          `;
          extraEl.innerHTML = `
            <div class="extra-box">
              <div class="panel-kicker" style="margin-bottom:6px;">Transformed Feature Matrix Preview (sklearn)</div>
              <table class="cm-table">
                <thead><tr>${data.headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
                <tbody>${data.rows.map(r => `<tr>${r.map(v => `<td>${escapeHtml(v)}</td>`).join('')}</tr>`).join('')}</tbody>
              </table>
            </div>
          `;

          ThreeStudio.clearWorld();
          for (let f = 0; f < 5; f++) {
            const zPos = (f - 2) * 1.1;
            const ringColor = data.isLeaky ? 0xf87171 : 0x00d8ff;
            ThreeStudio.addBoxWire(-2.4, 1.4, -0.35, 0.35, zPos - 0.35, zPos + 0.35, 0x00d8ff, 0.55);
            ThreeStudio.addBoxWire(1.6, 2.6, -0.35, 0.35, zPos - 0.35, zPos + 0.35, ringColor, 0.85);
            const valSphere = new THREE.Mesh(
              new THREE.OctahedronGeometry(0.18),
              new THREE.MeshBasicMaterial({ color: data.isLeaky ? 0xfca5a5 : 0xffffff, wireframe: true })
            );
            valSphere.position.set(2.1, 0, zPos);
            ThreeStudio.registerPoint(
              valSphere,
              `Fold ${f + 1} · Validation Split<br/>${data.isLeaky ? 'LEAKED: Pre-split scaler/selector saw these validation samples!' : 'ISOLATED: Fitted strictly on Fold Training rows'}`
            );
            if (data.isLeaky) {
              const leakLine = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(-0.5, 0, zPos),
                new THREE.Vector3(2.1, 0, zPos)
              ]);
              ThreeStudio.worldGroup.add(new THREE.Line(leakLine, new THREE.LineBasicMaterial({ color: 0xf87171, transparent: true, opacity: 0.75 })));
            }
          }
        };

        ctrlEl.querySelectorAll('[data-enc]').forEach(b => {
          b.onclick = () => { s.encodingMode = b.dataset.enc; renderSimulationTab(unit); };
        });
        ctrlEl.querySelectorAll('[data-wf]').forEach(b => {
          b.onclick = () => { s.workflowMode = b.dataset.wf; renderSimulationTab(unit); };
        });
        await updatePipe();
      }

      ctrlEl.querySelectorAll('[data-u4m]').forEach(b => {
        b.onclick = () => { s.mode = b.dataset.u4m; renderSimulationTab(unit); };
      });
    }
  }

  /* -------------------- Tab 02: Study Guide -------------------- */
  function renderNotesTab(unit) {
    const el = document.getElementById('tab-notes');
    el.innerHTML = unit.notes.map((n, idx) => `
      <article class="guide-card">
        <span class="guide-kicker">${escapeHtml(n.tag)}</span>
        <h2 class="guide-title">${escapeHtml(n.title)}</h2>
        <div class="analogy-box">
          <small>In Plain English</small>
          ${escapeHtml(n.analogy)}
        </div>
        <div class="guide-body">${n.body}</div>
        <div class="formula-pill">${escapeHtml(n.formula)}</div>
        <div class="snippet-box">
          <div class="snippet-head">
            <span>Python · Scikit-learn</span>
            <div class="snippet-actions">
              <button class="run-btn" data-run-idx="${idx}" type="button">▶ Run Live</button>
              <button class="copy-btn" data-copy-idx="${idx}" type="button">Copy</button>
            </div>
          </div>
          <pre class="snippet-pre"><code>${escapeHtml(n.code)}</code></pre>
          <div class="snippet-output" id="snip-out-${idx}"></div>
        </div>
      </article>
    `).join('');

    el.querySelectorAll('[data-copy-idx]').forEach(btn => {
      btn.onclick = () => {
        const code = unit.notes[+btn.dataset.copyIdx].code;
        if (navigator.clipboard) navigator.clipboard.writeText(code);
        btn.textContent = 'Copied ✓';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1300);
      };
    });

    el.querySelectorAll('[data-run-idx]').forEach(btn => {
      btn.onclick = async () => {
        const idx = +btn.dataset.runIdx;
        const outEl = el.querySelector(`#snip-out-${idx}`);
        outEl.style.display = 'block';
        outEl.classList.remove('err');
        outEl.textContent = 'Running on FastAPI Python backend…';
        try {
          const res = await apiPost('/api/run-snippet', { code: unit.notes[idx].code });
          outEl.textContent = res.output;
          if (!res.ok) outEl.classList.add('err');
        } catch (err) {
          outEl.classList.add('err');
          outEl.textContent = 'Execution error: ' + err.message;
        }
      };
    });
  }

  /* -------------------- Tab 03: Checklist & Quiz -------------------- */
  function renderSyllabusTab(unit) {
    const el = document.getElementById('tab-syllabus');
    const topicDone = unit.topics.filter((_, i) => state.progress.checked[`u${unit.id}_t${i}`]).length;
    const labDone = unit.lab.items.filter((_, i) => state.progress.checked[`u${unit.id}_l${i}`]).length;
    const quizDone = unit.quiz.filter((_, i) => state.progress.quizPassed[`u${unit.id}_q${i}`]).length;

    el.innerHTML = `
      <div class="check-stack">
        <div class="surface-card">
          <div class="panel-head">
            <span class="panel-kicker">Topics Covered</span>
            <span class="pill-meta">${topicDone} / ${unit.topics.length}</span>
          </div>
          <div class="panel-body" style="padding-top:10px;padding-bottom:10px;">
            <ul class="check-list">
              ${unit.topics.map((t, i) => {
                const key = `u${unit.id}_t${i}`;
                const done = !!state.progress.checked[key];
                return `
                  <li class="check-row ${done ? 'done' : ''}" data-chk="${key}">
                    <span class="chk-square">${done ? '✓' : ''}</span>
                    <span class="chk-label">${escapeHtml(t)}</span>
                  </li>
                `;
              }).join('')}
            </ul>
          </div>
        </div>

        <div class="surface-card">
          <div class="panel-head">
            <span class="panel-kicker">${escapeHtml(unit.lab.title)}</span>
            <span class="pill-meta">${labDone} / ${unit.lab.items.length}</span>
          </div>
          <div class="panel-body" style="padding-top:10px;padding-bottom:10px;">
            <ul class="check-list">
              ${unit.lab.items.map((item, i) => {
                const key = `u${unit.id}_l${i}`;
                const done = !!state.progress.checked[key];
                return `
                  <li class="check-row ${done ? 'done' : ''}" data-chk="${key}">
                    <span class="chk-square">${done ? '✓' : ''}</span>
                    <span class="chk-label">${escapeHtml(item)}</span>
                  </li>
                `;
              }).join('')}
            </ul>
          </div>
        </div>
      </div>

      <div class="surface-card">
        <div class="panel-head">
          <span class="panel-kicker">Quick Concept Check</span>
          <span class="tag-solid">${quizDone} / ${unit.quiz.length}</span>
        </div>
        <div class="quiz-stack">
          ${unit.quiz.map((q, qi) => {
            const qKey = `u${unit.id}_q${qi}`;
            const passed = !!state.progress.quizPassed[qKey];
            const fb = state.quizFeedback[qKey];
            return `
              <div class="quiz-box">
                <div class="quiz-meta">
                  <span>Question ${qi + 1} of ${unit.quiz.length}</span>
                  ${passed ? '<strong>Passed ✓</strong>' : ''}
                </div>
                <p class="quiz-q">${escapeHtml(q.question)}</p>
                <div class="quiz-opts">
                  ${q.options.map((opt, oi) => {
                    let cls = 'quiz-opt';
                    if (passed && oi === q.correct) cls += ' correct';
                    else if (fb && !fb.ok && fb.chosen === oi) cls += ' wrong';
                    return `<button class="${cls}" data-qk="${qKey}" data-qi="${qi}" data-oi="${oi}" type="button">${String.fromCharCode(65 + oi)}. ${escapeHtml(opt)}</button>`;
                  }).join('')}
                </div>
                ${passed ? `<div class="quiz-fb"><strong>Explanation:</strong> ${escapeHtml(q.explanation)}</div>`
                  : (fb && !fb.ok ? `<div class="quiz-fb" style="color:var(--wrong-ink);">Not quite — check the Study Guide tab and try again.</div>` : '')}
              </div>
            `;
          }).join('')}
        </div>
      </div>
    `;

    el.querySelectorAll('[data-chk]').forEach(li => {
      li.onclick = async () => {
        const k = li.dataset.chk;
        state.progress.checked[k] = !state.progress.checked[k];
        if (!state.progress.checked[k]) delete state.progress.checked[k];
        await syncProgressSave();
        renderAll();
      };
    });

    el.querySelectorAll('[data-qk]').forEach(btn => {
      btn.onclick = async () => {
        const qi = +btn.dataset.qi, oi = +btn.dataset.oi, qKey = btn.dataset.qk;
        const q = unit.quiz[qi];
        if (oi === q.correct) {
          state.progress.quizPassed[qKey] = true;
          state.quizFeedback[qKey] = { ok: true, chosen: oi };
          await syncProgressSave();
        } else {
          state.quizFeedback[qKey] = { ok: false, chosen: oi };
        }
        renderAll();
      };
    });
  }

  /* -------------------- Capstone View + Live FastAPI Predictor -------------------- */
  async function renderCapstoneView() {
    const cap = state.curriculum.capstone;
    const done = cap.steps.filter((_, i) => state.progress.checked[`cap_${i}`]).length;
    const pct = Math.round((done / cap.steps.length) * 100);
    const wrap = document.getElementById('capstone-view-wrapper');
    const ci = state.capstoneInput;

    wrap.innerHTML = `
      <section class="module-banner">
        <div class="banner-top">
          <span class="pill-meta">CAPSTONE · END-TO-END PIPELINE</span>
          <span class="pill-meta-outline">${done} / ${cap.steps.length} COMPLETED (${pct}%)</span>
        </div>
        <div class="banner-content">
          <div>
            <h1 class="display-title">${escapeHtml(cap.title)}</h1>
            <p class="banner-sub">${escapeHtml(cap.description)}</p>
          </div>
          <button id="cap-back-btn" class="btn-action-outline" type="button">← Back to Module ${state.activeUnitId}</button>
        </div>
      </section>

      <div class="capstone-grid">
        <div class="surface-card" style="padding:22px 24px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span class="panel-kicker">Project Milestones</span>
            <span class="mastery-num">${pct}%</span>
          </div>
          <div class="mastery-bar" style="width:100%;height:7px;">
            <div class="mastery-fill" style="width:${pct}%"></div>
          </div>
          <div class="cap-step-list">
            ${cap.steps.map((st, i) => {
              const key = `cap_${i}`;
              const isDone = !!state.progress.checked[key];
              return `
                <div class="cap-step ${isDone ? 'done' : ''}" data-cap="${key}">
                  <span class="chk-square" style="${isDone ? 'background:var(--ink);color:var(--bg-white);' : ''}">${isDone ? '✓' : ''}</span>
                  <span style="${isDone ? 'text-decoration:line-through;color:var(--ink-3);' : ''}">${escapeHtml(st)}</span>
                </div>
              `;
            }).join('')}
          </div>
        </div>

        <div class="surface-card">
          <div class="panel-head">
            <span class="panel-kicker">Live FastAPI Pipeline Predictor</span>
            <span class="tag-solid" id="cap-risk-tag">READY</span>
          </div>
          <div class="panel-body">
            <div class="ctrl-row">
              <div class="ctrl-label-row"><span>Monthly Income ($)</span><span class="ctrl-val" id="cap-inc-v">$${ci.monthlyIncome}</span></div>
              <input id="cap-inc" class="mono-slider" type="range" min="2200" max="15000" step="200" value="${ci.monthlyIncome}" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-label-row"><span>Years at Company</span><span class="ctrl-val" id="cap-yr-v">${ci.yearsAtCompany} yrs</span></div>
              <input id="cap-yr" class="mono-slider" type="range" min="0" max="20" step="1" value="${ci.yearsAtCompany}" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-label-row"><span>Job Satisfaction (1–4)</span><span class="ctrl-val" id="cap-sat-v">${ci.jobSatisfaction} / 4</span></div>
              <input id="cap-sat" class="mono-slider" type="range" min="1" max="4" step="1" value="${ci.jobSatisfaction}" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-label-row"><span>Work-Life Balance (1–4)</span><span class="ctrl-val" id="cap-wlb-v">${ci.workLifeBalance} / 4</span></div>
              <input id="cap-wlb" class="mono-slider" type="range" min="1" max="4" step="1" value="${ci.workLifeBalance}" />
            </div>
            <div class="ctrl-row">
              <div class="ctrl-label-row"><span>Overtime</span><span class="ctrl-val">${ci.overtime ? 'Yes' : 'No'}</span></div>
              <div class="seg-btn-group">
                <button class="seg-opt-btn ${ci.overtime ? 'active' : ''}" data-ot="1" type="button">Yes (Overtime)</button>
                <button class="seg-opt-btn ${!ci.overtime ? 'active' : ''}" data-ot="0" type="button">No Overtime</button>
              </div>
            </div>
            <div class="readout-grid">
              <div class="metric-box"><div class="metric-lbl">Attrition Probability</div><div class="metric-val" id="cap-prob">—</div></div>
              <div class="metric-box"><div class="metric-lbl">Model Forecast</div><div class="metric-val" id="cap-pred">—</div></div>
            </div>
            <div class="extra-box" id="cap-drivers" style="font-size:12.5px;color:var(--ink-2);"></div>
            <a href="/api/capstone/export" class="btn-action" style="text-align:center;text-decoration:none;">Download Trained .joblib Model</a>
          </div>
        </div>
      </div>
    `;

    wrap.querySelector('#cap-back-btn').onclick = () => { state.viewMode = 'unit'; renderAll(); };
    wrap.querySelectorAll('[data-cap]').forEach(card => {
      card.onclick = async () => {
        const k = card.dataset.cap;
        state.progress.checked[k] = !state.progress.checked[k];
        if (!state.progress.checked[k]) delete state.progress.checked[k];
        await syncProgressSave();
        renderAll();
      };
    });

    const updateCapPred = async () => {
      const res = await apiPost('/api/capstone/predict', ci);
      wrap.querySelector('#cap-risk-tag').textContent = res.riskTier;
      wrap.querySelector('#cap-prob').textContent = `${res.attritionProbability}%`;
      wrap.querySelector('#cap-pred').textContent = res.prediction;
      wrap.querySelector('#cap-drivers').innerHTML = `<strong>Key Drivers (5-Fold CV Acc: ${res.pipelineCvAccuracy}%):</strong><br/>${res.topDrivers.map(escapeHtml).join(' · ')}`;
    };

    wrap.querySelector('#cap-inc').oninput = (e) => { ci.monthlyIncome = +e.target.value; wrap.querySelector('#cap-inc-v').textContent = `$${ci.monthlyIncome}`; updateCapPred(); };
    wrap.querySelector('#cap-yr').oninput = (e) => { ci.yearsAtCompany = +e.target.value; wrap.querySelector('#cap-yr-v').textContent = `${ci.yearsAtCompany} yrs`; updateCapPred(); };
    wrap.querySelector('#cap-sat').oninput = (e) => { ci.jobSatisfaction = +e.target.value; wrap.querySelector('#cap-sat-v').textContent = `${ci.jobSatisfaction} / 4`; updateCapPred(); };
    wrap.querySelector('#cap-wlb').oninput = (e) => { ci.workLifeBalance = +e.target.value; wrap.querySelector('#cap-wlb-v').textContent = `${ci.workLifeBalance} / 4`; updateCapPred(); };
    wrap.querySelectorAll('[data-ot]').forEach(b => {
      b.onclick = () => { ci.overtime = b.dataset.ot === '1'; renderCapstoneView(); };
    });
    await updateCapPred();
  }

  /* -------------------- Timed 16-Question Course Exam -------------------- */
  function startExam() {
    if (state.exam.timerId) clearInterval(state.exam.timerId);
    const questions = [];
    state.curriculum.units.forEach(u => {
      u.quiz.forEach(q => questions.push({ ...q, unitId: u.id, unitTitle: u.title }));
    });
    // Shuffle order cleanly
    questions.sort(() => Math.random() - 0.5);
    state.exam = { active: true, questions, answers: {}, submitted: false, secondsLeft: 600, timerId: null };
    state.viewMode = 'exam';
    state.exam.timerId = setInterval(() => {
      if (state.exam.submitted || state.viewMode !== 'exam') return;
      state.exam.secondsLeft--;
      const tEl = document.getElementById('exam-timer-badge');
      if (tEl) {
        const m = String(Math.floor(state.exam.secondsLeft / 60)).padStart(2, '0');
        const s = String(state.exam.secondsLeft % 60).padStart(2, '0');
        tEl.textContent = `${m}:${s}`;
      }
      if (state.exam.secondsLeft <= 0) {
        state.exam.submitted = true;
        clearInterval(state.exam.timerId);
        renderExamView();
      }
    }, 1000);
    renderAll();
  }

  function renderExamView() {
    const wrap = document.getElementById('exam-view-wrapper');
    const ex = state.exam;
    const m = String(Math.floor(ex.secondsLeft / 60)).padStart(2, '0');
    const s = String(ex.secondsLeft % 60).padStart(2, '0');

    let totalRight = 0;
    const byUnit = { 1: { ok: 0, tot: 0 }, 2: { ok: 0, tot: 0 }, 3: { ok: 0, tot: 0 }, 4: { ok: 0, tot: 0 } };
    ex.questions.forEach((q, idx) => {
      byUnit[q.unitId].tot++;
      if (ex.answers[idx] === q.correct) { totalRight++; byUnit[q.unitId].ok++; }
    });

    wrap.innerHTML = `
      <section class="module-banner">
        <div class="banner-top">
          <span class="pill-meta">TIMED COURSE ASSESSMENT · UNITS 1–4</span>
          <span class="pill-meta-outline" id="exam-timer-badge">${ex.submitted ? 'GRADED' : `${m}:${s}`}</span>
        </div>
        <div class="banner-content">
          <div>
            <h1 class="display-title">Machine Learning Mastery Exam (${ex.questions.length} Questions)</h1>
            <p class="banner-sub">Test your readiness across Foundations, Supervised Learning, Unsupervised Learning, and Pipelines.</p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button id="exam-new-btn" class="btn-action-outline" type="button">Restart Exam</button>
            <button id="exam-exit-btn" class="btn-action-outline" type="button">← Back to Modules</button>
          </div>
        </div>
      </section>

      ${ex.submitted ? `
        <div class="surface-card" style="padding:22px 26px;margin-bottom:20px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
              <span class="panel-kicker">Final Score</span>
              <h2 class="display-title" style="margin:4px 0 0;">${totalRight} / ${ex.questions.length} (${Math.round((totalRight / ex.questions.length) * 100)}%)</h2>
            </div>
          </div>
          <div class="exam-summary-grid">
            ${[1, 2, 3, 4].map(uid => {
              const st = byUnit[uid];
              return `
                <div class="metric-box">
                  <div class="metric-lbl">Module 0${uid}</div>
                  <div class="metric-val">${st.ok} / ${st.tot}</div>
                  ${st.ok < st.tot ? `<button class="btn-text-muted" data-jump-unit="${uid}" type="button" style="margin-top:4px;">Review Module →</button>` : ''}
                </div>
              `;
            }).join('')}
          </div>
        </div>
      ` : ''}

      <div class="exam-grid">
        ${ex.questions.map((q, qi) => {
          const picked = ex.answers[qi];
          return `
            <div class="quiz-box">
              <div class="quiz-meta">
                <span>Q${qi + 1} · Module 0${q.unitId} (${escapeHtml(q.unitTitle)})</span>
                ${ex.submitted ? `<strong>${picked === q.correct ? 'PASS' : 'REVIEW'}</strong>` : ''}
              </div>
              <p class="quiz-q">${escapeHtml(q.question)}</p>
              <div class="quiz-opts">
                ${q.options.map((opt, oi) => {
                  let cls = 'quiz-opt';
                  if (!ex.submitted && picked === oi) cls += ' selected';
                  if (ex.submitted) {
                    if (oi === q.correct) cls += ' correct';
                    else if (picked === oi) cls += ' wrong';
                  }
                  return `<button class="${cls}" style="${!ex.submitted && picked === oi ? 'border-color:var(--ink);font-weight:600;' : ''}" data-exq="${qi}" data-exo="${oi}" ${ex.submitted ? 'disabled' : ''} type="button">${String.fromCharCode(65 + oi)}. ${escapeHtml(opt)}</button>`;
                }).join('')}
              </div>
              ${ex.submitted ? `<div class="quiz-fb"><strong>Explanation:</strong> ${escapeHtml(q.explanation)}</div>` : ''}
            </div>
          `;
        }).join('')}
      </div>

      ${!ex.submitted ? `
        <div style="margin-top:20px;display:flex;justify-content:flex-end;">
          <button id="exam-submit-btn" class="btn-action" type="button">Submit &amp; Grade Exam</button>
        </div>
      ` : ''}
    `;

    wrap.querySelectorAll('[data-exq]').forEach(btn => {
      btn.onclick = () => { ex.answers[+btn.dataset.exq] = +btn.dataset.exo; renderExamView(); };
    });
    wrap.querySelector('#exam-new-btn').onclick = startExam;
    wrap.querySelector('#exam-exit-btn').onclick = () => { state.viewMode = 'unit'; renderAll(); };
    wrap.querySelectorAll('[data-jump-unit]').forEach(btn => {
      btn.onclick = () => { state.viewMode = 'unit'; state.activeUnitId = +btn.dataset.jumpUnit; state.activeTab = 'notes'; renderAll(); };
    });
    const subBtn = wrap.querySelector('#exam-submit-btn');
    if (subBtn) subBtn.onclick = () => {
      ex.submitted = true;
      if (ex.timerId) clearInterval(ex.timerId);
      renderExamView();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    };
  }

  /* -------------------- Editable Python Code Sandbox -------------------- */
  function renderSandboxView() {
    const wrap = document.getElementById('sandbox-view-wrapper');
    const templates = {
      linreg: `from sklearn.linear_model import LinearRegression\nimport numpy as np\n\nX_demo = np.array([[1], [2], [3], [4], [5]])\ny_demo = np.array([2.1, 4.0, 5.9, 8.2, 10.1])\nreg = LinearRegression().fit(X_demo, y_demo)\nprint("Slope:", round(reg.coef_[0], 3), "Intercept:", round(reg.intercept_, 3))\nprint("Predict x=6 ->", round(reg.predict([[6]])[0], 2))`,
      knn: `from sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.metrics import accuracy_score\n\nknn = KNeighborsClassifier(n_neighbors=5)\nknn.fit(X_train_scaled, y_train)\npreds_knn = knn.predict(X_test_scaled)\nprint("k-NN Test Accuracy:", round(accuracy_score(y_test, preds_knn), 3))`,
      kmeans: `from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score\n\nkm_new = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(X_scaled)\nprint("Inertia (WCSS):", round(km_new.inertia_, 2))\nprint("Silhouette Score:", round(silhouette_score(X_scaled, km_new.labels_), 3))`,
      pipeline: `from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import cross_val_score\n\npipe = make_pipeline(StandardScaler(), LogisticRegression())\nscores = cross_val_score(pipe, X_train, y_train, cv=5)\nprint("5-Fold CV Mean:", round(scores.mean(), 3), "±", round(scores.std(), 3))`
    };
    if (!state.sandboxCode) state.sandboxCode = templates.linreg;

    wrap.innerHTML = `
      <section class="module-banner">
        <div class="banner-top">
          <span class="pill-meta">PYTHON CODE SANDBOX · FASTAPI + SCIKIT-LEARN</span>
          <span class="pill-meta-outline">Shortcut: Ctrl + Enter to Run</span>
        </div>
        <div class="banner-content">
          <div>
            <h1 class="display-title">Live Python &amp; Scikit-learn Sandbox</h1>
            <p class="banner-sub">Write or edit Python code below and execute it directly on the FastAPI backend. Pre-loaded variables: <code>np</code>, <code>df</code>, <code>X_train</code>, <code>X_test</code>, <code>y_train</code>, <code>y_test</code>, <code>X_scaled</code>.</p>
          </div>
          <button id="sb-back-btn" class="btn-action-outline" type="button">← Back to Modules</button>
        </div>
      </section>

      <div class="sandbox-grid">
        <div class="surface-card">
          <div class="panel-head">
            <span class="panel-kicker">Python Editor</span>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button class="btn-subtle-sm" data-sb-tpl="linreg" type="button">Linear Reg</button>
              <button class="btn-subtle-sm" data-sb-tpl="knn" type="button">k-NN</button>
              <button class="btn-subtle-sm" data-sb-tpl="kmeans" type="button">k-Means</button>
              <button class="btn-subtle-sm" data-sb-tpl="pipeline" type="button">Pipeline CV</button>
              <button id="sb-run-btn" class="btn-action" style="padding:5px 12px;font-size:11.5px;" type="button">▶ Run Code</button>
            </div>
          </div>
          <textarea id="sb-editor" class="sandbox-editor" spellcheck="false">${escapeHtml(state.sandboxCode)}</textarea>
        </div>

        <div class="surface-card">
          <div class="panel-head">
            <span class="panel-kicker">FastAPI Execution Output</span>
            <span class="mono-dim" id="sb-status">Ready</span>
          </div>
          <div id="sb-console" class="sandbox-console">// Click "▶ Run Code" or press Ctrl+Enter to execute on Python FastAPI backend…</div>
        </div>
      </div>
    `;

    const editor = wrap.querySelector('#sb-editor');
    const outEl = wrap.querySelector('#sb-console');
    const statusEl = wrap.querySelector('#sb-status');

    async function runNow() {
      state.sandboxCode = editor.value;
      statusEl.textContent = 'Running…';
      outEl.classList.remove('err');
      outEl.textContent = 'Executing on FastAPI Python backend…';
      try {
        const res = await apiPost('/api/run-snippet', { code: editor.value });
        outEl.textContent = res.output;
        statusEl.textContent = res.ok ? 'Done (0 errors)' : 'Error';
        if (!res.ok) outEl.classList.add('err');
      } catch (err) {
        statusEl.textContent = 'Network Error';
        outEl.classList.add('err');
        outEl.textContent = err.message;
      }
    }

    wrap.querySelector('#sb-run-btn').onclick = runNow;
    wrap.querySelector('#sb-back-btn').onclick = () => { state.viewMode = 'unit'; renderAll(); };
    editor.oninput = () => { state.sandboxCode = editor.value; };
    editor.onkeydown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runNow(); }
    };
    wrap.querySelectorAll('[data-sb-tpl]').forEach(b => {
      b.onclick = () => {
        state.sandboxCode = templates[b.dataset.sbTpl];
        editor.value = state.sandboxCode;
        runNow();
      };
    });
  }

  /* -------------------- Printable Lab Report View -------------------- */
  function renderReportView() {
    const wrap = document.getElementById('report-view-wrapper');
    const units = state.curriculum.units;
    const capSteps = state.curriculum.capstone.steps;
    const missions = state.progress.missions || {};
    const missionCount = [1, 2, 3, 4].filter(id => missions[`u${id}`]).length;
    let totalAll = capSteps.length, doneAll = capSteps.filter((_, i) => state.progress.checked[`cap_${i}`]).length;
    units.forEach(u => {
      const st = getUnitStats(u);
      totalAll += st.total;
      doneAll += st.done;
    });
    const overallPct = totalAll ? Math.round((doneAll / totalAll) * 100) : 0;
    const generatedAt = new Date().toLocaleString();

    wrap.innerHTML = `
      <div class="report-card">
        <div class="panel-head" style="margin-bottom:14px;">
          <div>
            <span class="pill-meta-outline">ETMLML305 · LAB PERFORMANCE REPORT</span>
            <h1 class="banner-title" style="font-size:28px;margin-top:8px;">Machine Learning Lab Transcript</h1>
            <p class="banner-sub" style="margin-bottom:0;">Generated ${escapeHtml(generatedAt)} · Python FastAPI + Scikit-learn Workbench</p>
          </div>
          <div class="seg-btn-group no-print" style="flex:0 0 auto;">
            <button id="rep-print-btn" class="btn-action" type="button">⎙ Print / Save PDF</button>
            <button id="rep-back-btn" class="btn-subtle-sm" type="button">← Back to Lab</button>
          </div>
        </div>

        <div class="readout-grid" style="margin-bottom:18px;">
          <div class="metric-box"><div class="metric-lbl">Overall Syllabus Mastery</div><div class="metric-val">${overallPct}% (${doneAll}/${totalAll})</div></div>
          <div class="metric-box"><div class="metric-lbl">3D Lab Missions Cleared</div><div class="metric-val">${missionCount} / 4</div></div>
          <div class="metric-box"><div class="metric-lbl">Capstone Steps Checked</div><div class="metric-val">${capSteps.filter((_, i) => state.progress.checked[`cap_${i}`]).length} / ${capSteps.length}</div></div>
          <div class="metric-box"><div class="metric-lbl">Status</div><div class="metric-val">${overallPct >= 80 ? 'CERTIFICATION READY' : 'IN PROGRESS'}</div></div>
        </div>

        <div class="report-grid">
          ${units.map(u => {
            const st = getUnitStats(u);
            const tDone = u.topics.filter((_, i) => state.progress.checked[`u${u.id}_t${i}`]).length;
            const lDone = u.lab.items.filter((_, i) => state.progress.checked[`u${u.id}_l${i}`]).length;
            const qDone = u.quiz.filter((_, i) => state.progress.quizPassed[`u${u.id}_q${i}`]).length;
            const mOk = !!missions[`u${u.id}`];
            return `
              <div class="surface-card" style="padding:18px 20px;">
                <div class="panel-head" style="margin-bottom:8px;">
                  <span class="panel-kicker">MODULE 0${u.id} · ${u.cos}</span>
                  <span class="mono-dim">${st.pct}%</span>
                </div>
                <h3 style="margin:0 0 8px 0;font-size:17px;">${escapeHtml(u.title)}</h3>
                <div style="font-size:13px;color:var(--ink-2);display:grid;gap:4px;">
                  <div>• Theory Topics: <strong>${tDone}/${u.topics.length}</strong></div>
                  <div>• Lab Tasks: <strong>${lDone}/${u.lab.items.length}</strong></div>
                  <div>• Mastery Quiz: <strong>${qDone}/${u.quiz.length}</strong></div>
                  <div>• 3D Lab Mission: <strong>${mOk ? 'CLEARED ✓' : 'Pending'}</strong></div>
                </div>
              </div>
            `;
          }).join('')}
        </div>

        <div class="surface-card" style="margin-top:16px;padding:18px 20px;">
          <div class="panel-kicker" style="margin-bottom:8px;">3D Lab Mission Log</div>
          <div style="display:grid;gap:6px;font-size:13px;">
            ${[1, 2, 3, 4].map(id => `
              <div><strong>[${missions[`u${id}`] ? 'PASS' : 'TODO'}]</strong> ${escapeHtml(LAB_MISSIONS[id])}</div>
            `).join('')}
          </div>
        </div>
      </div>
    `;

    wrap.querySelector('#rep-print-btn').onclick = () => window.print();
    wrap.querySelector('#rep-back-btn').onclick = () => { state.viewMode = 'unit'; renderAll(); };
  }

  /* -------------------- Master Render -------------------- */
  function renderAll() {
    if (!state.curriculum) return;
    updateHeaderProgress();
    const unitWrap = document.getElementById('unit-view-wrapper');
    const capWrap = document.getElementById('capstone-view-wrapper');
    const examWrap = document.getElementById('exam-view-wrapper');
    const sbWrap = document.getElementById('sandbox-view-wrapper');
    const repWrap = document.getElementById('report-view-wrapper');
    const examBtn = document.getElementById('exam-nav-btn');
    const sbBtn = document.getElementById('sandbox-nav-btn');
    const repBtn = document.getElementById('report-nav-btn');
    if (examBtn) examBtn.classList.toggle('active', state.viewMode === 'exam');
    if (sbBtn) sbBtn.classList.toggle('active', state.viewMode === 'sandbox');
    if (repBtn) repBtn.classList.toggle('active', state.viewMode === 'report');

    if (state.viewMode === 'capstone') {
      unitWrap.style.display = 'none';
      examWrap.style.display = 'none';
      sbWrap.style.display = 'none';
      repWrap.style.display = 'none';
      capWrap.style.display = 'block';
      renderCapstoneView();
      return;
    }
    if (state.viewMode === 'exam') {
      unitWrap.style.display = 'none';
      capWrap.style.display = 'none';
      sbWrap.style.display = 'none';
      repWrap.style.display = 'none';
      examWrap.style.display = 'block';
      renderExamView();
      return;
    }
    if (state.viewMode === 'sandbox') {
      unitWrap.style.display = 'none';
      capWrap.style.display = 'none';
      examWrap.style.display = 'none';
      repWrap.style.display = 'none';
      sbWrap.style.display = 'block';
      renderSandboxView();
      return;
    }
    if (state.viewMode === 'report') {
      unitWrap.style.display = 'none';
      capWrap.style.display = 'none';
      examWrap.style.display = 'none';
      sbWrap.style.display = 'none';
      repWrap.style.display = 'block';
      renderReportView();
      return;
    }

    capWrap.style.display = 'none';
    examWrap.style.display = 'none';
    sbWrap.style.display = 'none';
    repWrap.style.display = 'none';
    unitWrap.style.display = 'block';
    const unit = state.curriculum.units.find(u => u.id === state.activeUnitId) || state.curriculum.units[0];
    renderUnitHeader(unit);

    if (state.activeTab === 'sim') renderSimulationTab(unit);
    else if (state.activeTab === 'notes') renderNotesTab(unit);
    else renderSyllabusTab(unit);
  }

  /* -------------------- Theme & Live Day Clock -------------------- */
  function initThemeAndClock() {
    const THEME_KEY = 'atelier_ml_theme_v1';
    const themeBtn = document.getElementById('theme-toggle-btn');

    function applyTheme(mode) {
      if (mode === 'light') {
        document.documentElement.setAttribute('data-theme', 'light');
        if (themeBtn) themeBtn.textContent = '🌙 Dark';
      } else {
        document.documentElement.removeAttribute('data-theme');
        if (themeBtn) themeBtn.textContent = '☀ Light';
      }
      try { localStorage.setItem(THEME_KEY, mode); } catch (_) {}
    }

    const savedTheme = (() => {
      try { return localStorage.getItem(THEME_KEY) || 'dark'; } catch (_) { return 'dark'; }
    })();
    applyTheme(savedTheme);

    if (themeBtn) {
      themeBtn.onclick = () => {
        const isLight = document.documentElement.getAttribute('data-theme') === 'light';
        applyTheme(isLight ? 'dark' : 'light');
      };
    }

    const dayPill = document.getElementById('live-day-pill');
    function tickDayClock() {
      if (!dayPill) return;
      const now = new Date();
      const day = now.toLocaleDateString(undefined, { weekday: 'short' }).toUpperCase();
      const date = now.toLocaleDateString(undefined, { month: 'short', day: '2-digit' }).toUpperCase();
      const time = now.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
      dayPill.textContent = `${day} · ${date} · ${time}`;
    }
    tickDayClock();
    setInterval(tickDayClock, 10000);
  }

  /* -------------------- Bootstrap -------------------- */
  async function init() {
    initThemeAndClock();
    try {
      const health = await apiGet('/api/health');
      const pill = document.getElementById('api-status-pill');
      pill.textContent = 'FastAPI · Online';
      pill.classList.add('ok');
      state.curriculum = await apiGet('/api/curriculum');
      try {
        state.progress = await apiGet('/api/progress');
      } catch (_) {
        state.progress = JSON.parse(localStorage.getItem(LOCAL_KEY) || '{"checked":{},"quizPassed":{},"missions":{}}');
      }
      state.progress.missions = state.progress.missions || {};
    } catch (err) {
      document.getElementById('api-status-pill').textContent = 'API Offline';
      console.error(err);
      return;
    }

    document.getElementById('mobile-menu-btn').onclick = () => {
      document.getElementById('module-rail').classList.toggle('open');
      document.getElementById('rail-backdrop').classList.toggle('open');
    };
    document.getElementById('rail-backdrop').onclick = closeMobileRail;

    document.getElementById('brand-reset-btn').onclick = () => {
      state.viewMode = 'unit';
      state.activeUnitId = 1;
      state.activeTab = 'sim';
      closeMobileRail();
      renderAll();
    };
    document.getElementById('capstone-nav-btn').onclick = () => {
      state.viewMode = 'capstone';
      closeMobileRail();
      renderAll();
    };
    document.getElementById('sandbox-nav-btn').onclick = () => {
      state.viewMode = 'sandbox';
      closeMobileRail();
      renderAll();
    };
    document.getElementById('report-nav-btn').onclick = () => {
      state.viewMode = 'report';
      closeMobileRail();
      renderAll();
    };
    document.getElementById('exam-nav-btn').onclick = () => {
      closeMobileRail();
      startExam();
    };
    document.querySelectorAll('.switch-tab').forEach(tab => {
      tab.onclick = () => {
        state.activeTab = tab.dataset.tab;
        renderAll();
      };
    });
    document.getElementById('reset-orbit-btn').onclick = () => ThreeStudio.resetOrbit();
    document.getElementById('toggle-spin-btn').onclick = () => ThreeStudio.setAutoSpin(!ThreeStudio.autoRotate);
    document.getElementById('drag-mode-btn').onclick = () => {
      ThreeStudio.setDragMode(ThreeStudio.dragMode === 'orbit' ? 'zoom' : 'orbit');
    };
    document.getElementById('zoom-in-btn').onclick = () => ThreeStudio.zoomBy(-1.1);
    document.getElementById('zoom-out-btn').onclick = () => ThreeStudio.zoomBy(1.1);
    document.querySelectorAll('[data-cam]').forEach(btn => {
      btn.onclick = () => ThreeStudio.setPreset(btn.dataset.cam);
    });

    const resetArea = document.getElementById('footer-reset-area');
    function bindResetTrigger() {
      const trig = document.getElementById('reset-progress-trigger');
      if (!trig) return;
      trig.onclick = () => {
        resetArea.innerHTML = `
          <span style="font-size:11.5px;color:var(--ink-2);">Clear saved progress?</span>
          <div style="display:flex;gap:8px;margin-top:6px;">
            <button id="confirm-reset-yes" class="btn-subtle-sm" type="button">Confirm</button>
            <button id="confirm-reset-no" class="btn-text-muted" type="button">Cancel</button>
          </div>
        `;
        document.getElementById('confirm-reset-yes').onclick = async () => {
          state.progress = { checked: {}, quizPassed: {}, missions: {} };
          state.quizFeedback = {};
          localStorage.removeItem(LOCAL_KEY);
          await fetch('/api/progress', { method: 'DELETE' });
          resetArea.innerHTML = `<button id="reset-progress-trigger" class="btn-text-muted" type="button">Reset saved progress</button>`;
          bindResetTrigger();
          renderAll();
        };
        document.getElementById('confirm-reset-no').onclick = () => {
          resetArea.innerHTML = `<button id="reset-progress-trigger" class="btn-text-muted" type="button">Reset saved progress</button>`;
          bindResetTrigger();
        };
      };
    }
    bindResetTrigger();

    renderAll();
  }

  init();
})();
