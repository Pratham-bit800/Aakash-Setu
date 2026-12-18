/**
 * Akash Setu — 3D Satellite Tracking, Conjunction Screening & Avoidance Dashboard
 * ==============================================================================
 * Integrated 3D Earth, Orbit Trajectories, Conjunction Encounters,
 *          Nested Grid Refinements (0.01m), Avoidance Maneuver Planning,
 *          and ML Collision Risk Forecasting.
 *
 * Coordinate system:
 *   ECEF X -> Three.js +X  (0 lon, equator)
 *   ECEF Y -> Three.js +Z  (90E, equator)
 *   ECEF Z -> Three.js +Y  (north pole = up)
 *   Scale: 1 unit = 6371 km
 */

// ─── Constants ────────────────────────────────────────────────────────────────
const API_BASE             = (window.location.protocol === 'file:' || 
    (window.location.hostname === 'localhost' && window.location.port !== '5000') || 
    (window.location.hostname === '127.0.0.1' && window.location.port !== '5000'))
    ? 'http://127.0.0.1:5000'
    : '';
const EARTH_RADIUS_KM      = 6371;
const SCALE                = 1 / EARTH_RADIUS_KM;
const REFRESH_INTERVAL_MS  = 30000;
const DEFAULT_SAT_LIMIT    = 300;   // batch propagation size
const ORBIT_DISPLAY_LIMIT  = 300;   // how many active-sat orbits to pre-render

const ORBIT_DIM_COLOR_SAT     = 0x3663a8;  // normal active-sat orbit (deep space sapphire)
const ORBIT_DIM_COLOR_STATION = 0x00b875;  // normal station orbit (station emerald)
const ORBIT_DIM_OPACITY       = 0.28;
const ORBIT_SEL_COLOR_SAT     = 0x4db8ff;  // selected active-sat orbit (luminous cyan)
const ORBIT_SEL_COLOR_STATION = 0x00ffaa;  // selected station orbit (luminous mint)
const ORBIT_SEL_OPACITY       = 0.95;

// Conjunction & Avoidance Colors
const CONJUNCTION_COLOR_1     = 0xff3355;  // primary satellite orbit
const CONJUNCTION_COLOR_2     = 0xffaa22;  // secondary satellite orbit
const MANEUVER_ORBIT_COLOR    = 0x00f0ff;  // post-burn maneuver trajectory (cyan)

// ─── State ────────────────────────────────────────────────────────────────────
let scene, camera, renderer, controls;
let earthMesh, atmosphereMesh;
let satPoints          = null;        // Compatibility Points object
let satelliteModels    = new Map();   // norad_id -> THREE.Group (3D spacecraft meshes)
let satelliteColliders = [];          // raycast targets for clicking satellites
let satTemplate        = null;        // cached reusable standard satellite template
let stationTemplate    = null;        // cached reusable space station template
let solarTexture       = null;        // shared procedural photovoltaic texture
let goldFoilTexture    = null;        // shared procedural MLI gold foil texture
let stationPanelTex    = null;        // shared station solar panel texture

let orbitLines         = new Map();   // norad_id -> THREE.Line (persistent)
let selectedMarker     = null;        // aerospace targeting reticle for selected satellite
let conjunctionLines   = [];          // highlighted conjunction lines
let conjunctionMarker  = null;        // 3D group for conjunction encounter marker
let maneuverOrbitLine  = null;        // 3D line for post-burn maneuver trajectory

let satellites         = [];          // metadata from /api/satellites
let positions          = [];          // current ECEF positions from /api/propagate
let selectedNoradId    = null;
let currentMode        = 'tracker';   // 'tracker', 'screening', 'avoidance', 'ml_risk'
let activeAlertData    = null;        // selected conjunction alert
let searchQuery        = '';
let sourceFilter       = 'all';
let refreshTimer       = null;
let raycaster          = new THREE.Raycaster();
let mouse              = new THREE.Vector2();

// Continuous Live Animation State
let satelliteMetaMap   = new Map();   // norad_id -> metadata object (period_min, etc.)
let lastFrameTime      = performance.now();
let currentSimTimeMs   = null;        // continuous live simulation clock in milliseconds
const _tempSearchPt    = new THREE.Vector3();
const _satTempTan      = new THREE.Vector3();
const _satRotMatrix    = new THREE.Matrix4();
const _satNorthPole    = new THREE.Vector3(0, 1, 0);

// ─── Initialization ───────────────────────────────────────────────────────────
async function init() {
    setupScene();
    buildEarth();
    buildStars();
    buildLighting();
    buildControls();
    animate();
    setupUIListeners();

    try {
        await loadSatellites();
        await refreshPositions();
        await refreshOrbitBatch();
        await loadMLModelInfo();
        await loadSimulationScenarios();
        hideLoading();
        startAutoRefresh();
    } catch (err) {
        console.error('Initialization error:', err);
        const el = document.querySelector('.loading-text');
        if (el) {
            el.innerHTML = `⚠️ Failed to connect to API: ${err.message}<br><small style="color:var(--text-muted);display:block;margin-top:6px;">Please ensure the Flask backend is running on <code>http://127.0.0.1:5000</code>.<br>Start command: <code>python backend/app.py</code></small>`;
        }
        const statsEl = document.getElementById('stats-text');
        if (statsEl) {
            statsEl.textContent = 'Backend Offline';
            statsEl.style.color = 'var(--danger)';
        }
    }
}

function setupScene() {
    const canvas = document.getElementById('globe-canvas');
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060913);

    camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 100);
    camera.position.set(0, 1.2, 3.2);

    window.addEventListener('resize', onWindowResize);
}

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}

function buildEarth() {
    const geo = new THREE.SphereGeometry(1, 64, 64);

    // ------------------------------------------------------------------
    // Procedural "Blue Marble" fallback canvas (2048 x 1024)
    // Built immediately so the globe shows instantly while any
    // external texture loads in the background.
    // ------------------------------------------------------------------
    function makeProceduralTexture() {
        const W = 2048, H = 1024;
        const c = document.createElement('canvas');
        c.width = W; c.height = H;
        const ctx = c.getContext('2d');

        // --- ocean base ---
        const og = ctx.createLinearGradient(0, 0, 0, H);
        og.addColorStop(0.00, '#04101e');
        og.addColorStop(0.10, '#062040');
        og.addColorStop(0.28, '#0b2d58');
        og.addColorStop(0.50, '#0d3a72');
        og.addColorStop(0.72, '#0b2d58');
        og.addColorStop(0.90, '#062040');
        og.addColorStop(1.00, '#04101e');
        ctx.fillStyle = og;
        ctx.fillRect(0, 0, W, H);

        // ocean shimmer rows
        for (let r = 0; r < H; r++) {
            const v = Math.sin(r/H*Math.PI*18)*0.014 + Math.cos(r/H*Math.PI*9)*0.009;
            if (Math.abs(v) > 0.003) {
                ctx.fillStyle = v > 0 ? `rgba(30,90,180,${v*0.22})` : `rgba(2,10,30,${-v*0.18})`;
                ctx.fillRect(0, r, W, 1);
            }
        }

        function px(lon, lat) { return { x:(lon+180)/360*W, y:(90-lat)/180*H }; }
        function ell(cLon, cLat, rLon, rLat, color, n) {
            n = n||48;
            ctx.beginPath();
            const first = px(cLon+rLon, cLat);
            ctx.moveTo(first.x, first.y);
            for (let i=1; i<=n; i++) {
                const a = i/n*Math.PI*2;
                const p = px(cLon+rLon*Math.cos(a), cLat+rLat*Math.sin(a));
                ctx.lineTo(p.x, p.y);
            }
            ctx.closePath();
            ctx.fillStyle = color;
            ctx.fill();
        }

        // continents
        ell(22,4,27,37,'#2e5518'); ell(22,4,25,35,'#3d6222');
        ell(18,20,15,9,'#7e6232'); ell(22,26,16,8,'#8c7240');
        ell(15,53,25,17,'#2c4a1a'); ell(15,54,23,15,'#3e5a28');
        ell(80,47,67,29,'#263c18'); ell(80,47,65,27,'#3a5620');
        ell(56,25,13,9,'#b8a268'); ell(90,42,22,11,'#8c8462');
        ell(106,23,11,8,'#4c6e2a'); ell(138,36,7,7,'#3a5620');
        ell(78,30,11,7,'#7e8c72');
        ell(-98,47,41,27,'#273c18'); ell(-98,47,39,25,'#3c5620');
        ell(-110,40,15,11,'#7c6a42'); ell(-108,34,11,9,'#a47c4a');
        ell(-58,-12,22,35,'#2e6020'); ell(-58,-12,20,33,'#3c6628');
        ell(-66,-22,8,7,'#6c7244'); ell(-66,-38,7,9,'#5c6244');
        ell(134,-26,22,15,'#6c4c22'); ell(134,-26,20,13,'#8c6232');
        ell(148,-30,6,6,'#4c6228');
        ell(-42,72,19,13,'#ccdcec'); ell(-42,72,17,11,'#dde8f4');
        ctx.fillStyle='#c4d8e8';
        ctx.fillRect(0,H*0.84,W,H*0.16);

        // polar caps
        let g = ctx.createRadialGradient(W/2,0,0,W/2,0,H*0.14);
        g.addColorStop(0,'rgba(228,242,255,0.97)'); g.addColorStop(1,'rgba(200,225,248,0)');
        ctx.fillStyle=g; ctx.fillRect(0,0,W,H*0.18);
        g = ctx.createRadialGradient(W/2,H,0,W/2,H,H*0.15);
        g.addColorStop(0,'rgba(228,242,255,0.99)'); g.addColorStop(1,'rgba(200,225,248,0)');
        ctx.fillStyle=g; ctx.fillRect(0,H*0.83,W,H*0.17);

        // clouds
        ctx.globalAlpha = 0.42;
        let s = 137;
        function rng(){ s=(s*1664525+1013904223)&0xffffffff; return (s>>>0)/0xffffffff; }
        for (let i=0;i<120;i++){
            const cy=rng()*H, cx=rng()*W, cw=50+rng()*200, ch=10+rng()*28;
            const lat=90-(cy/H)*180;
            if(rng()>0.45+0.45*Math.abs(Math.sin(lat*Math.PI/90))) continue;
            const cg=ctx.createRadialGradient(cx,cy,0,cx,cy,cw*0.6);
            cg.addColorStop(0,'rgba(255,255,255,0.78)');
            cg.addColorStop(0.5,'rgba(240,248,255,0.32)');
            cg.addColorStop(1,'rgba(240,248,255,0)');
            ctx.save(); ctx.scale(1,ch/(cw*0.6));
            ctx.beginPath(); ctx.arc(cx,cy*(cw*0.6)/ch,cw*0.6,0,Math.PI*2);
            ctx.fillStyle=cg; ctx.fill(); ctx.restore();
        }
        ctx.globalAlpha=1;
        return c;
    }

    // ------------------------------------------------------------------
    // Specular map (ocean shiny, land matte, ice semi-shiny)
    // ------------------------------------------------------------------
    function makeSpecularMap() {
        const W=2048,H=1024;
        const c=document.createElement('canvas'); c.width=W; c.height=H;
        const ctx=c.getContext('2d');
        ctx.fillStyle='#5a7080'; ctx.fillRect(0,0,W,H); // ocean shiny
        function px(lon,lat){return{x:(lon+180)/360*W,y:(90-lat)/180*H};}
        function ell(cLon,cLat,rLon,rLat,n){
            n=n||48;
            ctx.beginPath();
            const first=px(cLon+rLon,cLat); ctx.moveTo(first.x,first.y);
            for(let i=1;i<=n;i++){const a=i/n*Math.PI*2;const p=px(cLon+rLon*Math.cos(a),cLat+rLat*Math.sin(a));ctx.lineTo(p.x,p.y);}
            ctx.closePath(); ctx.fillStyle='#080808'; ctx.fill();
        }
        ell(22,4,25,35); ell(15,54,23,15); ell(80,47,65,27);
        ell(56,25,13,9); ell(-98,47,39,25); ell(-58,-12,20,33);
        ell(134,-26,20,13); ell(-42,72,17,11);
        ctx.fillStyle='#080808'; ctx.fillRect(0,H*0.84,W,H*0.16);
        let g=ctx.createRadialGradient(W/2,0,0,W/2,0,H*0.14);
        g.addColorStop(0,'rgba(170,190,210,1)'); g.addColorStop(1,'rgba(170,190,210,0)');
        ctx.fillStyle=g; ctx.fillRect(0,0,W,H*0.18);
        g=ctx.createRadialGradient(W/2,H,0,W/2,H,H*0.15);
        g.addColorStop(0,'rgba(170,190,210,1)'); g.addColorStop(1,'rgba(170,190,210,0)');
        ctx.fillStyle=g; ctx.fillRect(0,H*0.83,W,H*0.17);
        return c;
    }

    // ------------------------------------------------------------------
    // Build initial material with procedural texture
    // ------------------------------------------------------------------
    const aniso = renderer.capabilities.getMaxAnisotropy();
    const procTex  = new THREE.CanvasTexture(makeProceduralTexture());
    procTex.anisotropy = aniso;
    const specTex   = new THREE.CanvasTexture(makeSpecularMap());

    const mat = new THREE.MeshPhongMaterial({
        map:          procTex,
        specularMap:  specTex,
        specular:     new THREE.Color(0x6699cc),
        shininess:    80,
        emissive:     new THREE.Color(0x020810),
        emissiveIntensity: 1.0,
    });

    earthMesh = new THREE.Mesh(geo, mat);
    scene.add(earthMesh);

    // ------------------------------------------------------------------
    // Attempt to load a high-quality Blue Marble texture.
    // Falls back silently to the procedural canvas if unreachable.
    // Sources are tried in order; first success wins.
    // ------------------------------------------------------------------
    const TEXTURE_URLS = [
        'https://cdn.jsdelivr.net/npm/three-globe@2.31.0/example/img/earth-blue-marble.jpg',
        'https://unpkg.com/three-globe@2.31.0/example/img/earth-blue-marble.jpg',
        'https://raw.githubusercontent.com/turban/webgl-earth/master/images/2_no_clouds_4k.jpg',
    ];

    (function tryLoad(urls) {
        if (!urls.length) return; // all failed, keep procedural
        const loader = new THREE.TextureLoader();
        loader.crossOrigin = 'anonymous';
        loader.load(
            urls[0],
            function(tex) {            // success
                tex.anisotropy = aniso;
                mat.map = tex;
                mat.needsUpdate = true;
                procTex.dispose();     // free memory
            },
            undefined,
            function() {               // error → try next
                tryLoad(urls.slice(1));
            }
        );
    })(TEXTURE_URLS);

    // Atmosphere glow removed per user request.
    // atmosphereMesh kept as null so other code referencing it stays safe.
    atmosphereMesh = null;
}

function buildStars() {
    const count = 1200;
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count * 3; i += 3) {
        const r = 40 + Math.random() * 40;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        pos[i]   = r * Math.sin(phi) * Math.cos(theta);
        pos[i+1] = r * Math.cos(phi);
        pos[i+2] = r * Math.sin(phi) * Math.sin(theta);
    }
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({ color: 0x88aacc, size: 0.15, transparent: true, opacity: 0.7 });
    scene.add(new THREE.Points(geo, mat));
}

function buildLighting() {
    // Soft dark-blue ambient so night side is very dark (matches reference)
    scene.add(new THREE.AmbientLight(0x12233a, 0.55));
    // Sun: warm-white, high intensity for strong day-side illumination
    const sun = new THREE.DirectionalLight(0xfff5e8, 3.0);
    sun.position.set(5, 2, 4);
    scene.add(sun);
    // Subtle earthshine: very dim cold blue on the night hemisphere
    const fill = new THREE.DirectionalLight(0x1a3a8a, 0.18);
    fill.position.set(-5, -1, -3);
    scene.add(fill);
}

function buildControls() {
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.minDistance = 1.2;
    controls.maxDistance = 12;
    controls.target.set(0, 0, 0);
}

function animate() {
    requestAnimationFrame(animate);
    controls.update();

    const now = performance.now();
    const deltaSec = Math.min((now - lastFrameTime) / 1000, 0.1);
    lastFrameTime = now;

    // 1. Live Continuous Satellite Movement
    updateContinuousSatellitePositions(deltaSec);

    // 2. Advance live simulation clock in top header
    if (currentSimTimeMs) {
        currentSimTimeMs += deltaSec * 1000;
        const simTimeEl = document.getElementById('sim-time');
        if (simTimeEl) {
            const d = new Date(currentSimTimeMs);
            simTimeEl.textContent = d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
        }
    }

    const time = Date.now();

    // Controlled scale compensation based on camera distance so satellite models
    // remain crisp, legible, and recognizable at all zoom levels without ballooning.
    if (camera && satelliteModels && satelliteModels.size > 0) {
        const camPos = camera.position;
        satelliteModels.forEach(satGroup => {
            const dist = camPos.distanceTo(satGroup.position);
            const isStation = satGroup.userData.isStation;
            const isSelected = (satGroup.userData.norad_id === selectedNoradId);

            // Moderate increase in default base scale for all satellites:
            // Stations: 0.018 (up from 0.012), Satellites: 0.014 (up from 0.009) - ~1.5x larger, easy to see against Earth
            const baseScale = isStation ? 0.018 : 0.014;
            const distScale = Math.max(0.65, Math.min(2.4, dist * 0.45));
            const selMultiplier = isSelected ? 1.35 : 1.0;

            // Target multiplier: ~1.75x for the two participants while simulation is actively running
            const isHighlighted = !!satGroup.userData.isSimHighlighted;
            const targetSimMultiplier = isHighlighted ? 1.75 : 1.0;

            if (satGroup.userData.currentSimMultiplier === undefined) {
                satGroup.userData.currentSimMultiplier = targetSimMultiplier;
            } else {
                // Smooth transition (lerp) to avoid abrupt size pops
                satGroup.userData.currentSimMultiplier += (targetSimMultiplier - satGroup.userData.currentSimMultiplier) * 0.12;
                if (Math.abs(satGroup.userData.currentSimMultiplier - targetSimMultiplier) < 0.002) {
                    satGroup.userData.currentSimMultiplier = targetSimMultiplier;
                }
            }

            const finalScale = baseScale * distScale * selMultiplier * satGroup.userData.currentSimMultiplier;
            satGroup.scale.set(finalScale, finalScale, finalScale);
        });
    }

    // Animate the two collision avoidance simulation circles (billboard orientation, distance scaling, glowing pulse)
    [simPrimaryCircle, simSecondaryCircle].forEach((circle, idx) => {
        if (circle && circle.visible) {
            circle.quaternion.copy(camera.quaternion);
            const dist = camera.position.distanceTo(circle.position);
            const s = Math.max(0.038, Math.min(0.095, dist * 0.028));
            circle.scale.set(s, s, s);

            const pulseRing = circle.getObjectByName('pulseRing');
            if (pulseRing) {
                const phase = (idx === 0) ? 0 : Math.PI;
                const pScale = 1.0 + 0.16 * Math.sin(time * 0.007 + phase);
                pulseRing.scale.set(pScale, pScale, pScale);
                pulseRing.material.opacity = 0.45 + 0.3 * Math.sin(time * 0.007 + phase);
            }
        }
    });

    // Selected satellite aerospace targeting reticle animation
    if (selectedMarker && selectedMarker.visible) {
        if (selectedNoradId && satelliteModels.has(selectedNoradId)) {
            selectedMarker.position.copy(satelliteModels.get(selectedNoradId).position);
        }
        selectedMarker.quaternion.copy(camera.quaternion);
        selectedMarker.rotation.z = time * 0.0015;
        const pulse = 1.0 + 0.08 * Math.sin(time * 0.005);
        selectedMarker.scale.set(pulse, pulse, pulse);
    }

    renderer.render(scene, camera);
}

function findClosestUOnCurve(curve, pt) {
    if (!curve) return 0;
    const samples = 48;
    let closestU = 0;
    let minDistSq = Infinity;

    for (let i = 0; i < samples; i++) {
        const u = i / samples;
        curve.getPointAt(u, _tempSearchPt);
        const dSq = _tempSearchPt.distanceToSquared(pt);
        if (dSq < minDistSq) {
            minDistSq = dSq;
            closestU = u;
        }
    }

    const span = 1.0 / samples;
    const fineSamples = 6;
    for (let j = -fineSamples; j <= fineSamples; j++) {
        let u = (closestU + (j / fineSamples) * span + 1.0) % 1.0;
        curve.getPointAt(u, _tempSearchPt);
        const dSq = _tempSearchPt.distanceToSquared(pt);
        if (dSq < minDistSq) {
            minDistSq = dSq;
            closestU = u;
        }
    }

    return closestU;
}

function updateContinuousSatellitePositions(deltaSec) {
    if (!satelliteModels || satelliteModels.size === 0) return;

    satelliteModels.forEach(satGroup => {
        // Skip satellites actively driven by collision avoidance simulation playback
        if (satGroup.userData.isSimActive) return;

        const curve = satGroup.userData.orbitCurve;
        const periodSec = satGroup.userData.orbitPeriodSec || 5568;

        if (curve) {
            if (satGroup.userData.orbitU === undefined) {
                satGroup.userData.orbitU = findClosestUOnCurve(curve, satGroup.position);
            }

            // Smoothly blend pending phase synchronization adjustment from periodic backend updates
            if (satGroup.userData.pendingUAdjustment) {
                const adj = satGroup.userData.pendingUAdjustment * Math.min(1.0, deltaSec * 3.0);
                satGroup.userData.orbitU = (satGroup.userData.orbitU + adj + 1.0) % 1.0;
                satGroup.userData.pendingUAdjustment -= adj;
                if (Math.abs(satGroup.userData.pendingUAdjustment) < 0.00001) {
                    satGroup.userData.pendingUAdjustment = 0;
                }
            }

            // Advance orbit parameter u according to physical orbital speed
            const du = deltaSec / periodSec;
            satGroup.userData.orbitU = (satGroup.userData.orbitU + du) % 1.0;

            // 1. Continuous Position on Orbit
            curve.getPointAt(satGroup.userData.orbitU, satGroup.position);

            // 2. Continuous LVLH Flight Orientation (wings normal to orbit, nadir to Earth center)
            curve.getTangentAt(satGroup.userData.orbitU, _satTempTan);
            let vel = _satTempTan.normalize();
            const nadir = satGroup.position.clone().negate().normalize();
            const cross = new THREE.Vector3().crossVectors(nadir, vel).normalize();
            vel = new THREE.Vector3().crossVectors(cross, nadir).normalize();

            _satRotMatrix.makeBasis(cross, nadir.clone().negate(), vel);
            satGroup.quaternion.setFromRotationMatrix(_satRotMatrix);

        } else if (satGroup.userData.velocity) {
            // Dead-reckoning fallback if orbit curve has not loaded yet
            satGroup.position.addScaledVector(satGroup.userData.velocity, deltaSec);

            const nadir = satGroup.position.clone().negate().normalize();
            let vel = satGroup.userData.velocity.clone().normalize();
            const cross = new THREE.Vector3().crossVectors(nadir, vel).normalize();
            vel = new THREE.Vector3().crossVectors(cross, nadir).normalize();

            _satRotMatrix.makeBasis(cross, nadir.clone().negate(), vel);
            satGroup.quaternion.setFromRotationMatrix(_satRotMatrix);
        }
    });
}

function ecefToThree(x, y, z) {
    return new THREE.Vector3(x * SCALE, z * SCALE, y * SCALE);
}

// ============================================================================
// REALISTIC 3D SPACECRAFT PROCEDURAL TEXTURES & MODEL TEMPLATES
// ============================================================================

function createSolarPanelTexture(isStation = false) {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');

    // Deep space navy photovoltaic base
    ctx.fillStyle = isStation ? '#0c1a2e' : '#0a162b';
    ctx.fillRect(0, 0, 256, 128);

    const cols = 8;
    const rows = 4;
    const padding = 3;
    const cellW = (256 - padding * (cols + 1)) / cols;
    const cellH = (128 - padding * (rows + 1)) / rows;

    for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
            const x = padding + c * (cellW + padding);
            const y = padding + r * (cellH + padding);

            const grad = ctx.createLinearGradient(x, y, x + cellW, y + cellH);
            if (isStation) {
                // Station array (subtle gold-amber tone reflection)
                grad.addColorStop(0, '#102844');
                grad.addColorStop(0.5, '#1e3c66');
                grad.addColorStop(1, '#122238');
            } else {
                grad.addColorStop(0, '#10274c');
                grad.addColorStop(0.5, '#19396e');
                grad.addColorStop(1, '#0e2344');
            }
            ctx.fillStyle = grad;
            ctx.fillRect(x, y, cellW, cellH);

            // Fine silver contact grid lines
            ctx.strokeStyle = 'rgba(160, 205, 255, 0.28)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(x, y + cellH * 0.33);
            ctx.lineTo(x + cellW, y + cellH * 0.33);
            ctx.moveTo(x, y + cellH * 0.67);
            ctx.lineTo(x + cellW, y + cellH * 0.67);
            ctx.stroke();

            // Central electrical collector busbar
            ctx.strokeStyle = 'rgba(230, 242, 255, 0.55)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(x + cellW * 0.5, y);
            ctx.lineTo(x + cellW * 0.5, y + cellH);
            ctx.stroke();
        }
    }

    // Outer metallic structural border
    ctx.strokeStyle = 'rgba(180, 205, 230, 0.7)';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(1, 1, 254, 126);

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    return tex;
}

function createGoldFoilTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#c59d35';
    ctx.fillRect(0, 0, 128, 128);

    // Multi-Layer Insulation (MLI) crinkle pattern
    for (let i = 0; i < 350; i++) {
        const x = Math.random() * 128;
        const y = Math.random() * 128;
        const w = 2 + Math.random() * 8;
        const h = 2 + Math.random() * 8;
        ctx.fillStyle = (Math.random() > 0.5) ? 'rgba(255, 235, 145, 0.25)' : 'rgba(130, 85, 15, 0.22)';
        ctx.fillRect(x, y, w, h);
    }
    const tex = new THREE.CanvasTexture(canvas);
    return tex;
}

// Shared Materials & Templates
let satGoldBusMaterial = null;
let satTitaniumMaterial = null;
let satSolarMaterial = null;
let satAntennaMaterial = null;
let satGoldFeedMaterial = null;
let stationWhiteMaterial = null;
let stationTrussMaterial = null;
let stationSolarMaterial = null;
let colliderMaterial = null;

function ensureSatelliteTemplates() {
    if (satTemplate && stationTemplate) return;

    solarTexture = createSolarPanelTexture(false);
    stationPanelTex = createSolarPanelTexture(true);
    goldFoilTexture = createGoldFoilTexture();

    satGoldBusMaterial = new THREE.MeshStandardMaterial({
        color: 0xd4af37,
        map: goldFoilTexture,
        roughness: 0.32,
        metalness: 0.82,
        bumpMap: goldFoilTexture,
        bumpScale: 0.04
    });

    satTitaniumMaterial = new THREE.MeshStandardMaterial({
        color: 0x7c8a99,
        roughness: 0.25,
        metalness: 0.90
    });

    satSolarMaterial = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: solarTexture,
        roughness: 0.22,
        metalness: 0.45
    });

    satAntennaMaterial = new THREE.MeshStandardMaterial({
        color: 0xe8edf2,
        roughness: 0.28,
        metalness: 0.75
    });

    satGoldFeedMaterial = new THREE.MeshStandardMaterial({
        color: 0xf5b700,
        roughness: 0.20,
        metalness: 0.88
    });

    stationWhiteMaterial = new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        roughness: 0.28,
        metalness: 0.55
    });

    stationTrussMaterial = new THREE.MeshStandardMaterial({
        color: 0x3d4852,
        roughness: 0.35,
        metalness: 0.90
    });

    stationSolarMaterial = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: stationPanelTex,
        roughness: 0.25,
        metalness: 0.45
    });

    colliderMaterial = new THREE.MeshBasicMaterial({ visible: false });

    satTemplate = buildSatelliteTemplate();
    stationTemplate = buildSpaceStationTemplate();
}

function buildSatelliteTemplate() {
    const group = new THREE.Group();

    // 1. Central bus (cuboid chassis with gold MLI thermal foil)
    const busGeo = new THREE.BoxGeometry(0.8, 1.2, 0.8);
    const busMesh = new THREE.Mesh(busGeo, satGoldBusMaterial);
    group.add(busMesh);

    // 2. Upper avionics / payload deck
    const deckGeo = new THREE.BoxGeometry(0.65, 0.2, 0.65);
    const deckMesh = new THREE.Mesh(deckGeo, satTitaniumMaterial);
    deckMesh.position.y = 0.7;
    group.add(deckMesh);

    // 3. Lower propulsion / apogee engine nozzle
    const engineGeo = new THREE.ConeGeometry(0.24, 0.35, 12, 1, true);
    const engineMesh = new THREE.Mesh(engineGeo, satTitaniumMaterial);
    engineMesh.rotation.x = Math.PI;
    engineMesh.position.y = -0.75;
    group.add(engineMesh);

    // 4. Dual symmetrical solar array wings
    const boomGeo = new THREE.CylinderGeometry(0.04, 0.04, 0.5, 8);
    const panelGeo = new THREE.BoxGeometry(1.6, 0.85, 0.04);
    const frameGeo = new THREE.BoxGeometry(1.64, 0.89, 0.038);

    // Port wing (-X)
    const portBoom = new THREE.Mesh(boomGeo, satTitaniumMaterial);
    portBoom.rotation.z = Math.PI / 2;
    portBoom.position.x = -0.65;
    group.add(portBoom);

    const portPanel = new THREE.Mesh(panelGeo, satSolarMaterial);
    portPanel.position.x = -1.7;
    group.add(portPanel);

    const portFrame = new THREE.Mesh(frameGeo, satTitaniumMaterial);
    portFrame.position.copy(portPanel.position);
    portFrame.scale.set(1.02, 1.04, 0.8);
    group.add(portFrame);

    // Starboard wing (+X)
    const starBoom = new THREE.Mesh(boomGeo, satTitaniumMaterial);
    starBoom.rotation.z = -Math.PI / 2;
    starBoom.position.x = 0.65;
    group.add(starBoom);

    const starPanel = new THREE.Mesh(panelGeo, satSolarMaterial);
    starPanel.position.x = 1.7;
    group.add(starPanel);

    const starFrame = new THREE.Mesh(frameGeo, satTitaniumMaterial);
    starFrame.position.copy(starPanel.position);
    starFrame.scale.set(1.02, 1.04, 0.8);
    group.add(starFrame);

    // 5. Communications Dish Antenna (parabolic reflector pointing Nadir in local frame)
    const dishGeo = new THREE.SphereGeometry(0.38, 16, 8, 0, Math.PI * 2, 0, Math.PI * 0.42);
    const dishMesh = new THREE.Mesh(dishGeo, satAntennaMaterial);
    dishMesh.rotation.x = Math.PI / 2;
    dishMesh.position.set(0, 0, 0.55);
    group.add(dishMesh);

    const feedGeo = new THREE.ConeGeometry(0.06, 0.22, 8);
    const feedMesh = new THREE.Mesh(feedGeo, satGoldFeedMaterial);
    feedMesh.rotation.x = -Math.PI / 2;
    feedMesh.position.set(0, 0, 0.72);
    group.add(feedMesh);

    // 6. Omni telemetry antenna mast
    const mastGeo = new THREE.CylinderGeometry(0.015, 0.015, 0.6, 6);
    const mastMesh = new THREE.Mesh(mastGeo, satTitaniumMaterial);
    mastMesh.position.set(0.28, 0.95, -0.2);
    group.add(mastMesh);

    // 7. Raycast collider sphere
    const colliderGeo = new THREE.SphereGeometry(1.6, 8, 8);
    const colliderMesh = new THREE.Mesh(colliderGeo, colliderMaterial);
    colliderMesh.userData = { isCollider: true };
    group.add(colliderMesh);

    return group;
}

function buildSpaceStationTemplate() {
    const group = new THREE.Group();

    // 1. Central pressurized modules
    const modCoreGeo = new THREE.CylinderGeometry(0.45, 0.45, 2.4, 16);
    const modCore = new THREE.Mesh(modCoreGeo, stationWhiteMaterial);
    modCore.rotation.z = Math.PI / 2;
    group.add(modCore);

    const modCrossGeo = new THREE.CylinderGeometry(0.42, 0.42, 1.6, 14);
    const modCross = new THREE.Mesh(modCrossGeo, stationWhiteMaterial);
    modCross.rotation.x = Math.PI / 2;
    group.add(modCross);

    // Docking cupolas
    const nodeGeo = new THREE.SphereGeometry(0.32, 12, 10);
    const nodeMesh = new THREE.Mesh(nodeGeo, satTitaniumMaterial);
    group.add(nodeMesh);

    // 2. Integrated Truss Structure (girder along X)
    const trussGeo = new THREE.BoxGeometry(4.8, 0.16, 0.16);
    const trussMesh = new THREE.Mesh(trussGeo, stationTrussMaterial);
    trussMesh.position.y = 0.55;
    group.add(trussMesh);

    // 3. Four Massive Solar Array Wings (2 port, 2 starboard)
    const arrayGeo = new THREE.BoxGeometry(1.8, 0.7, 0.03);

    const p1 = new THREE.Mesh(arrayGeo, stationSolarMaterial);
    p1.position.set(-2.0, 1.25, 0);
    group.add(p1);
    const p2 = new THREE.Mesh(arrayGeo, stationSolarMaterial);
    p2.position.set(-2.0, -0.15, 0);
    group.add(p2);

    const s1 = new THREE.Mesh(arrayGeo, stationSolarMaterial);
    s1.position.set(2.0, 1.25, 0);
    group.add(s1);
    const s2 = new THREE.Mesh(arrayGeo, stationSolarMaterial);
    s2.position.set(2.0, -0.15, 0);
    group.add(s2);

    // 4. Thermal Control Radiator Panels (white perpendicular fins)
    const radGeo = new THREE.BoxGeometry(0.04, 0.9, 0.7);
    const radPort = new THREE.Mesh(radGeo, stationWhiteMaterial);
    radPort.position.set(-0.85, 0.55, 0);
    group.add(radPort);
    const radStar = new THREE.Mesh(radGeo, stationWhiteMaterial);
    radStar.position.set(0.85, 0.55, 0);
    group.add(radStar);

    // 5. Communications Dish
    const dishGeo = new THREE.SphereGeometry(0.4, 14, 8, 0, Math.PI * 2, 0, Math.PI * 0.42);
    const dishMesh = new THREE.Mesh(dishGeo, satAntennaMaterial);
    dishMesh.rotation.x = Math.PI / 2;
    dishMesh.position.set(0, -0.65, 0.8);
    group.add(dishMesh);

    // 6. Raycast collider sphere
    const colliderGeo = new THREE.SphereGeometry(2.5, 8, 8);
    const colliderMesh = new THREE.Mesh(colliderGeo, colliderMaterial);
    colliderMesh.userData = { isCollider: true };
    group.add(colliderMesh);

    return group;
}

function createSelectionReticle() {
    const group = new THREE.Group();

    // 1. Sleek aerospace outer targeting ring (fine golden ring)
    const ringGeo = new THREE.RingGeometry(0.038, 0.042, 32);
    const ringMat = new THREE.MeshBasicMaterial({
        color: 0xffd043,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    group.add(ring);

    // 2. Corner bracket reticles (4 tick marks)
    const tickGeo = new THREE.BufferGeometry();
    const tickPts = [];
    const r1 = 0.046, r2 = 0.054;
    for (let a = 0; a < 4; a++) {
        const ang = (a * Math.PI) / 2 + Math.PI / 4;
        const cos = Math.cos(ang), sin = Math.sin(ang);
        tickPts.push(new THREE.Vector3(cos * r1, sin * r1, 0));
        tickPts.push(new THREE.Vector3(cos * r2, sin * r2, 0));
    }
    tickGeo.setFromPoints(tickPts);
    const tickMat = new THREE.LineBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.9
    });
    const ticks = new THREE.LineSegments(tickGeo, tickMat);
    group.add(ticks);

    // 3. Subtle inner beacon aura
    const innerGeo = new THREE.SphereGeometry(0.015, 16, 16);
    const innerMat = new THREE.MeshBasicMaterial({
        color: 0xffd043,
        transparent: true,
        opacity: 0.65,
        wireframe: true
    });
    const inner = new THREE.Mesh(innerGeo, innerMat);
    group.add(inner);

    group.renderOrder = 20;
    return group;
}

// ─── Data Loading ─────────────────────────────────────────────────────────────

// ─── UI Helper Functions ──────────────────────────────────────────────────────
function updateTimeDisplay(iso) {
    if (iso) {
        currentSimTimeMs = new Date(iso.replace(' ', 'T')).getTime();
    }
    const el = document.getElementById('sim-time');
    if (el && currentSimTimeMs) {
        const d = new Date(currentSimTimeMs);
        el.textContent = d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    }
}

function updateStats() {
    const el = document.getElementById('stats-text');
    if (!el) return;
    const stations = satellites.filter(s => s.source === 'stations').length;
    el.textContent = `${satellites.length.toLocaleString()} satellites · ${stations} stations`;
}

function updateSatList() {
    const container = document.getElementById('sat-list');
    if (!container) return;

    let list = satellites;
    if (sourceFilter !== 'all') list = list.filter(s => s.source === sourceFilter);
    if (searchQuery) {
        const q = searchQuery.toUpperCase();
        list = list.filter(s => s.name.toUpperCase().includes(q) || String(s.norad_id).includes(q));
    }

    const show = list.slice(0, 200);
    container.innerHTML = show.map(s => {
        const isStation = s.source === 'stations';
        const sel = s.norad_id === selectedNoradId;
        const pos = positions.find(p => p.norad_id === s.norad_id);
        const alt = pos ? Math.round(pos.alt_km) + ' km' : '—';
        return `<div class="sat-item${isStation ? ' station' : ''}${sel ? ' selected' : ''}"
                     data-norad="${s.norad_id}" onclick="selectSat(${s.norad_id})">
            <div class="sat-dot"></div>
            <div class="sat-info">
                <div class="sat-name">${esc(s.name)}</div>
                <div class="sat-meta">${s.norad_id} · ${isStation ? 'Station' : 'Satellite'}</div>
            </div>
            <div class="sat-alt">${alt}</div>
            ${s.stale ? '<span class="stale-badge">STALE</span>' : ''}
        </div>`;
    }).join('');

    if (list.length > 200) {
        container.innerHTML += `<div style="text-align:center;padding:12px;color:var(--text-muted);font-size:12px;">
            Showing 200 of ${list.length.toLocaleString()} · Refine search to see more</div>`;
    }
}

function hideLoading() {
    const el = document.getElementById('loading-overlay');
    if (el) {
        el.classList.add('fade-out');
        setTimeout(() => el.remove(), 600);
    }
}

function esc(s) {
    return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;')
        .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function clearManeuverLine() {
    clearManeuverTrajectory();
}

async function loadSatellites() {
    const res = await fetch(`${API_BASE}/api/satellites`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    satellites = data.satellites;
    satelliteMetaMap.clear();
    satellites.forEach(s => satelliteMetaMap.set(s.norad_id, s));
    updateStats();
    updateSatList();
}

async function refreshPositions() {
    const res = await fetch(`${API_BASE}/api/propagate?limit=${DEFAULT_SAT_LIMIT}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    positions = data.positions;
    updateTimeDisplay(data.timestamp);
    buildSatPoints();
}

async function refreshOrbitBatch() {
    if (!satellites || satellites.length === 0) return;
    const ids = satellites.slice(0, ORBIT_DISPLAY_LIMIT).map(s => s.norad_id).join(',');
    const res = await fetch(`${API_BASE}/api/orbit_batch?norad_ids=${ids}&steps=60`);
    if (!res.ok) return;
    const data = await res.json();
    for (const item of (data.orbits || [])) {
        upsertOrbitLine(item.norad_id, item.source, item.orbit_path, item.stale);
    }
}

function upsertOrbitLine(noradId, source, orbitPath, stale) {
    if (!orbitPath || orbitPath.length < 2) return;
    const isStation = source === 'stations';
    
    // Parse coordinates and convert to Three.js world space
    const rawPoints = orbitPath.map(p => {
        const x = (p.x !== undefined) ? p.x : p[0];
        const y = (p.y !== undefined) ? p.y : p[1];
        const z = (p.z !== undefined) ? p.z : p[2];
        return ecefToThree(x, y, z);
    }).filter(v => isFinite(v.x) && isFinite(v.y) && isFinite(v.z));

    if (rawPoints.length < 2) return;

    // Smooth curve interpolation via CatmullRomCurve3:
    // Uses centripetal parameterization to guarantee zero overshoot or wild loops
    let displayPoints = rawPoints;
    let curve = null;
    if (rawPoints.length >= 6) {
        try {
            curve = new THREE.CatmullRomCurve3(rawPoints, true, 'centripetal', 0.5);
            const numSamples = Math.min(360, Math.max(180, rawPoints.length * 3));
            displayPoints = curve.getPoints(numSamples);
        } catch (e) {
            displayPoints = rawPoints;
            curve = null;
        }
    } else {
        displayPoints.push(displayPoints[0].clone());
    }

    const geo = new THREE.BufferGeometry().setFromPoints(displayPoints);

    if (orbitLines.has(noradId)) {
        const existing = orbitLines.get(noradId);
        existing.geometry.dispose();
        existing.geometry = geo;
        existing.userData.curve = curve;
    } else {
        const col = isStation ? ORBIT_DIM_COLOR_STATION : ORBIT_DIM_COLOR_SAT;
        const opacity = isStation ? 0.38 : ORBIT_DIM_OPACITY;
        const mat = new THREE.LineBasicMaterial({
            color: col,
            transparent: true,
            opacity: opacity,
            linewidth: 1
        });
        const line = new THREE.Line(geo, mat);
        line.userData = { noradId, source, stale, originalColor: col, originalOpacity: opacity, curve: curve };
        line.frustumCulled = false;
        scene.add(line);
        orbitLines.set(noradId, line);
    }

    // Attach curve to existing satellite model and initialize continuous parameter u
    if (satelliteModels.has(noradId) && curve) {
        const satGroup = satelliteModels.get(noradId);
        satGroup.userData.orbitCurve = curve;
        if (satGroup.userData.orbitU === undefined) {
            satGroup.userData.orbitU = findClosestUOnCurve(curve, satGroup.position);
        }
    }
}

function updateSatelliteModels() {
    ensureSatelliteTemplates();

    const valid = positions.filter(p => !p.error);
    const validIds = new Set(valid.map(p => p.norad_id));

    // Remove obsolete models when satellites leave the active set (preserve active simulation satellites)
    satelliteModels.forEach((model, noradId) => {
        if (!validIds.has(noradId) && !model.userData.isSimActive) {
            scene.remove(model);
            satelliteModels.delete(noradId);
        }
    });

    satelliteColliders = [];

    const rotMatrix = new THREE.Matrix4();
    const northPole = new THREE.Vector3(0, 1, 0);

    for (let i = 0; i < valid.length; i++) {
        const p = valid[i];
        const v = ecefToThree(p.x, p.y, p.z);
        const isStation = (p.source === 'stations');
        const isSelected = (p.norad_id === selectedNoradId);
        const meta = satelliteMetaMap.get(p.norad_id);
        const periodSec = (meta && meta.period_min > 0) ? (meta.period_min * 60) : 5568;

        let satGroup = satelliteModels.get(p.norad_id);
        if (!satGroup) {
            const template = isStation ? stationTemplate : satTemplate;
            satGroup = template.clone();
            satGroup.userData = {
                norad_id: p.norad_id,
                name: p.name,
                isStation: isStation,
                orbitPeriodSec: periodSec,
            };
            satGroup.traverse(child => {
                if (child.userData && child.userData.isCollider) {
                    child.userData.norad_id = p.norad_id;
                    satelliteColliders.push(child);
                }
            });
            scene.add(satGroup);
            satelliteModels.set(p.norad_id, satGroup);

            // Connect existing orbit curve if already loaded
            if (orbitLines.has(p.norad_id)) {
                const line = orbitLines.get(p.norad_id);
                if (line.userData.curve) {
                    satGroup.userData.orbitCurve = line.userData.curve;
                    satGroup.userData.orbitU = findClosestUOnCurve(line.userData.curve, v);
                }
            }

            // Initial placement and orientation on first spawn
            satGroup.position.copy(v);
            const nadir = v.clone().negate().normalize();
            let vel = new THREE.Vector3().crossVectors(northPole, v).normalize();
            if (vel.lengthSq() < 0.001) vel.set(0, 0, 1);
            const cross = new THREE.Vector3().crossVectors(nadir, vel).normalize();
            vel = new THREE.Vector3().crossVectors(cross, nadir).normalize();
            rotMatrix.makeBasis(cross, nadir.clone().negate(), vel);
            satGroup.quaternion.setFromRotationMatrix(rotMatrix);
        } else {
            satGroup.traverse(child => {
                if (child.userData && child.userData.isCollider) {
                    satelliteColliders.push(child);
                }
            });
            satGroup.userData.orbitPeriodSec = periodSec;

            if (!satGroup.userData.orbitCurve && orbitLines.has(p.norad_id)) {
                const line = orbitLines.get(p.norad_id);
                if (line.userData.curve) {
                    satGroup.userData.orbitCurve = line.userData.curve;
                    satGroup.userData.orbitU = findClosestUOnCurve(line.userData.curve, satGroup.position);
                }
            }
        }

        // If satellite is actively being driven by collision simulation playback, do not overwrite position
        if (satGroup.userData.isSimActive) {
            satGroup.userData.originalSimPos = v.clone();
            satGroup.visible = false;
            continue;
        }

        // Smooth synchronization with live backend data:
        // Do NOT abruptly jump/snap!
        if (satGroup.userData.orbitCurve) {
            const targetU = findClosestUOnCurve(satGroup.userData.orbitCurve, v);
            if (satGroup.userData.orbitU === undefined) {
                satGroup.userData.orbitU = targetU;
                satGroup.userData.orbitCurve.getPointAt(targetU, satGroup.position);
            } else {
                let diff = targetU - satGroup.userData.orbitU;
                if (diff > 0.5) diff -= 1.0;
                if (diff < -0.5) diff += 1.0;
                // Store pending adjustment to smoothly blend over animation frames
                satGroup.userData.pendingUAdjustment = diff;
            }
        } else {
            const dtSec = REFRESH_INTERVAL_MS / 1000;
            satGroup.userData.velocity = v.clone().sub(satGroup.position).multiplyScalar(1 / dtSec);
            satGroup.position.lerp(v, 0.15);
        }

        satGroup.userData.isSelected = isSelected;
    }

    // Retain collision avoidance simulation circle colliders
    [simPrimaryCircle, simSecondaryCircle].forEach(circle => {
        if (circle) {
            circle.traverse(child => {
                if (child.userData && child.userData.isCollider) {
                    satelliteColliders.push(child);
                }
            });
        }
    });
}

function buildSatPoints() {
    // 1. Update full 3D realistic spacecraft models
    updateSatelliteModels();

    // 2. Maintain lightweight Points object with visible: false for complete backward compatibility
    const valid = positions.filter(p => !p.error);
    const count = valid.length;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
        const p = valid[i];
        const v = ecefToThree(p.x, p.y, p.z);
        pos[i*3]   = v.x;
        pos[i*3+1] = v.y;
        pos[i*3+2] = v.z;
    }

    if (satPoints) {
        satPoints.geometry.dispose();
        scene.remove(satPoints);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 15);
    const mat = new THREE.PointsMaterial({ size: 1, visible: false });
    satPoints = new THREE.Points(geo, mat);
    satPoints.frustumCulled = false;
    scene.add(satPoints);
}

function highlightOrbit(noradId) {
    resetOrbitHighlights();
    const line = orbitLines.get(noradId);
    if (!line) return;
    const isStation = line.userData.source === 'stations';
    line.material.color.setHex(isStation ? ORBIT_SEL_COLOR_STATION : ORBIT_SEL_COLOR_SAT);
    line.material.opacity = ORBIT_SEL_OPACITY;
    line.material.linewidth = 2;
    line.renderOrder = 10;
}

function resetOrbitHighlights() {
    orbitLines.forEach(line => {
        line.material.color.setHex(line.userData.originalColor);
        line.material.opacity = line.userData.originalOpacity;
        line.material.linewidth = 1;
        line.renderOrder = 0;
    });
}

async function selectSat(noradId) {
    selectedNoradId = noradId;
    highlightOrbit(noradId);
    buildSatPoints();

    const pos = positions.find(p => p.norad_id === noradId);
    if (pos && !pos.error) {
        const v = ecefToThree(pos.x, pos.y, pos.z);
        if (!selectedMarker) {
            selectedMarker = createSelectionReticle();
            scene.add(selectedMarker);
        }
        selectedMarker.position.copy(v);
        selectedMarker.visible = true;
    }

    try {
        const res = await fetch(`${API_BASE}/api/propagate_one?norad_id=${noradId}`);
        if (res.ok) {
            const data = await res.json();
            upsertOrbitLine(noradId, data.source, data.orbit_path, data.stale);
            highlightOrbit(noradId);
            showSatelliteDetail(data);
        }
    } catch (e) {
        console.error(e);
    }
}

function deselectSat() {
    selectedNoradId = null;
    activeAlertData = null;
    resetOrbitHighlights();
    clearConjunctionOverlay();
    clearManeuverLine();
    buildSatPoints();
    if (selectedMarker) selectedMarker.visible = false;
    const panel = document.getElementById('detail-panel');
    if (panel) panel.classList.add('hidden');
}

function startAutoRefresh() {
    if (refreshTimer) clearInterval(refreshTimer);
    refreshTimer = setInterval(async () => {
        try {
            await refreshPositions();
        } catch (e) {
            console.warn('Auto refresh error:', e);
        }
    }, REFRESH_INTERVAL_MS);
}

// ── Conjunction Screening Integration ──
async function runScreening() {
    const btn = document.getElementById('btn-run-screen');
    const statusEl = document.getElementById('screening-status');
    const listEl = document.getElementById('conjunctions-list');

    const thresholdKm = parseFloat(document.getElementById('screen-threshold').value) || 50.0;
    const horizonHrs = parseFloat(document.getElementById('screen-horizon').value) || 3.0;
    const limit = parseInt(document.getElementById('screen-sample').value) || 60;

    btn.disabled = true;
    btn.innerHTML = '⏳ Screening Catalog…';
    statusEl.innerHTML = `Propagating candidate orbits over ${horizonHrs}h horizon (threshold: ${thresholdKm} km)…`;

    try {
        const horizonMin = horizonHrs * 60;
        const res = await fetch(`${API_BASE}/api/screen?threshold_km=${thresholdKm}&horizon_minutes=${horizonMin}&limit=${limit}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        const alerts = data.alerts || [];
        statusEl.innerHTML = `✅ Run Complete: Screened <strong>${data.total_pairs_screened || (limit*(limit-1)/2)}</strong> pairs. Found <strong>${alerts.length}</strong> close-approach alerts.`;

        if (alerts.length === 0) {
            listEl.innerHTML = '<div class="empty-state">No close approaches detected within threshold. Try increasing threshold km.</div>';
            return;
        }

        listEl.innerHTML = '';
        alerts.forEach((alert, idx) => {
            const isCritical = alert.miss_distance_km < 10.0;
            const badgeClass = isCritical ? 'alert-badge-critical' : 'alert-badge-warning';
            const badgeText = isCritical ? 'CRITICAL' : 'WARNING';

            const card = document.createElement('div');
            card.className = 'alert-card';
            card.dataset.index = idx;
            card.innerHTML = `
                <div class="alert-header">
                    <div class="alert-names">⚠️ ${esc(alert.name_1)} ↔ ${esc(alert.name_2)}</div>
                    <span class="alert-badge ${badgeClass}">${badgeText}</span>
                </div>
                <div class="alert-meta">
                    <span>Miss Dist: <span class="alert-miss-distance">${alert.miss_distance_km.toFixed(2)} km</span></span>
                    <span>Rel Speed: ${(alert.relative_speed_km_s || 0).toFixed(1)} km/s</span>
                </div>
                <div class="alert-meta" style="font-size:10px;">
                    <span>TCA: ${alert.tca_utc ? alert.tca_utc.replace('T', ' ').substring(0, 19) : 'T+'+alert.tca_minutes_from_start.toFixed(1)+'m'}</span>
                    <span style="color:var(--accent);font-weight:600;">View in 3D ➔</span>
                </div>
            `;
            card.addEventListener('click', () => {
                document.querySelectorAll('.alert-card').forEach(c => c.classList.remove('selected'));
                card.classList.add('selected');
                selectConjunction(alert);
            });
            listEl.appendChild(card);
        });

    } catch (err) {
        statusEl.innerHTML = `❌ Screening error: ${err.message}`;
    } finally {
        btn.disabled = false;
        btn.innerHTML = '⚡ Run Collision Screening';
    }
}

async function selectConjunction(alert) {
    activeAlertData = alert;
    resetOrbitHighlights();
    clearConjunctionOverlay();
    clearManeuverLine();

    const n1 = alert.norad_id_1;
    const n2 = alert.norad_id_2;

    await ensureOrbitLoaded(n1);
    await ensureOrbitLoaded(n2);

    const line1 = orbitLines.get(n1);
    const line2 = orbitLines.get(n2);

    if (line1) {
        line1.material.color.setHex(CONJUNCTION_COLOR_1);
        line1.material.opacity = 1.0;
        line1.material.linewidth = 2;
    }
    if (line2) {
        line2.material.color.setHex(CONJUNCTION_COLOR_2);
        line2.material.opacity = 1.0;
        line2.material.linewidth = 2;
    }

    const pos1 = positions.find(p => p.norad_id === n1);
    const pos2 = positions.find(p => p.norad_id === n2);

    conjunctionMarker = new THREE.Group();
    if (pos1 && pos2 && !pos1.error && !pos2.error) {
        const v1 = ecefToThree(pos1.x, pos1.y, pos1.z);
        const v2 = ecefToThree(pos2.x, pos2.y, pos2.z);

        const mid = new THREE.Vector3().addVectors(v1, v2).multiplyScalar(0.5);
        const sphereGeo = new THREE.SphereGeometry(0.03, 16, 16);
        const sphereMat = new THREE.MeshBasicMaterial({ color: 0xff3355, transparent: true, opacity: 0.85 });
        const sphere = new THREE.Mesh(sphereGeo, sphereMat);
        sphere.position.copy(mid);
        conjunctionMarker.add(sphere);

        const lineGeo = new THREE.BufferGeometry().setFromPoints([v1, v2]);
        const lineMat = new THREE.LineDashedMaterial({ color: 0xff8598, dashSize: 0.02, gapSize: 0.01 });
        const connLine = new THREE.Line(lineGeo, lineMat);
        connLine.computeLineDistances();
        conjunctionMarker.add(connLine);

        scene.add(conjunctionMarker);
        controls.target.copy(mid);
    }

    showConjunctionDetail(alert);
}

function clearConjunctionOverlay() {
    if (conjunctionMarker) {
        scene.remove(conjunctionMarker);
        conjunctionMarker = null;
    }
}

async function ensureOrbitLoaded(noradId) {
    if (orbitLines.has(noradId)) return;
    try {
        const res = await fetch(`${API_BASE}/api/propagate_one?norad_id=${noradId}`);
        if (res.ok) {
            const data = await res.json();
            upsertOrbitLine(noradId, data.source, data.orbit_path, data.stale);
        }
    } catch (e) {
        console.warn(e);
    }
}

// ── Grid Refinement Handler ──
async function runGridRefinement(noradA, noradB) {
    const btn = document.getElementById('btn-grid-refine');
    const resultEl = document.getElementById(`refine-result-${noradA}-${noradB}`) || document.getElementById('grid-refine-result');
    if (btn) { btn.disabled = true; btn.innerHTML = '⏳ Refining TCA (0.01m)…'; }
    if (resultEl) {
        resultEl.style.display = 'grid';
        resultEl.innerHTML = '<div style="grid-column: span 2; padding:8px; color:var(--text-muted); font-size:11px;">Computing 0.01m nested grid refinement...</div>';
    }

    try {
        const res = await fetch(`${API_BASE}/api/analyse/pair?norad_a=${noradA}&norad_b=${noradB}&threshold_km=50.0&target_resolution_m=0.01`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const analysis = (data.grid_analyses || [])[0];

        if (!analysis) {
            if (resultEl) resultEl.innerHTML = '<div class="telemetry-item" style="color:var(--warning);grid-column:span 2;">No grid alert produced for this pair.</div>';
            return;
        }

        resultEl.innerHTML = `
            <div class="telemetry-item">
                <div class="telemetry-label">Refined Miss Distance</div>
                <div class="telemetry-val" style="color:#00ffaa">${analysis.refined_miss_distance_m.toFixed(2)} m</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Spatial Resolution</div>
                <div class="telemetry-val">${(analysis.spatial_resolution_m * 100).toFixed(2)} cm</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Iterations Used</div>
                <div class="telemetry-val">${analysis.iterations_used} steps</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Convergence Status</div>
                <div class="telemetry-val" style="font-size:10px">${analysis.stop_reason}</div>
            </div>
            <div style="grid-column: span 2; font-size:10px; color:var(--text-muted); padding:4px 0;">
                Accuracy note: ${analysis.accuracy_disclaimer}
            </div>
        `;
    } catch (err) {
        resultEl.innerHTML = `<div style="color:#ff4d6a;font-size:11px;">Error: ${err.message}</div>`;
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '🎯 Run 0.01m Nested Grid Refinement'; }
    }
}

// ── Avoidance Maneuver Trajectory Visualization ──
let activeManeuverLine = null;
let activeManeuverMarker = null;

function clearManeuverTrajectory() {
    if (activeManeuverLine && scene) {
        scene.remove(activeManeuverLine);
        if (activeManeuverLine.geometry) activeManeuverLine.geometry.dispose();
        if (activeManeuverLine.material) activeManeuverLine.material.dispose();
        activeManeuverLine = null;
    }
    if (activeManeuverMarker && scene) {
        scene.remove(activeManeuverMarker);
        if (activeManeuverMarker.geometry) activeManeuverMarker.geometry.dispose();
        if (activeManeuverMarker.material) activeManeuverMarker.material.dispose();
        activeManeuverMarker = null;
    }
}

function renderManeuverTrajectory(orbitPathCoords, colorHex = 0x00f0ff) {
    clearManeuverTrajectory();
    if (!orbitPathCoords || orbitPathCoords.length < 2) return;

    const rawPoints = [];
    for (const pt of orbitPathCoords) {
        rawPoints.push(ecefToThree(pt[0], pt[1], pt[2]));
    }

    let displayPoints = rawPoints;
    if (rawPoints.length >= 6) {
        try {
            const curve = new THREE.CatmullRomCurve3(rawPoints, true, 'centripetal', 0.5);
            displayPoints = curve.getPoints(Math.min(360, Math.max(180, rawPoints.length * 3)));
        } catch (e) {
            displayPoints = rawPoints;
        }
    } else {
        displayPoints.push(displayPoints[0].clone());
    }

    const geometry = new THREE.BufferGeometry().setFromPoints(displayPoints);
    const material = new THREE.LineBasicMaterial({
        color: colorHex,
        linewidth: 2,
        transparent: true,
        opacity: 0.95
    });

    activeManeuverLine = new THREE.LineLoop(geometry, material);
    activeManeuverLine.renderOrder = 15;
    scene.add(activeManeuverLine);

    if (displayPoints.length > 0) {
        const markerGeo = new THREE.RingGeometry(0.025, 0.035, 24);
        const markerMat = new THREE.MeshBasicMaterial({ color: 0x00f0ff, side: THREE.DoubleSide, transparent: true, opacity: 0.9 });
        activeManeuverMarker = new THREE.Mesh(markerGeo, markerMat);
        activeManeuverMarker.position.copy(displayPoints[0]);
        if (camera) activeManeuverMarker.quaternion.copy(camera.quaternion);
        scene.add(activeManeuverMarker);
    }
}

// ── Maneuver Planning ──
async function planAvoidanceManeuver(customNoradA = null, customNoradB = null) {
    const noradA = customNoradA || document.getElementById('avoid-norad-a')?.value || '25544';
    const noradB = customNoradB || document.getElementById('avoid-norad-b')?.value || '36086';
    const dv = parseFloat(document.getElementById('avoid-dv')?.value || '0.5');
    const clearance = parseFloat(document.getElementById('avoid-clearance')?.value || '15.0');
    const container = document.getElementById('avoidance-candidates-list');
    const btn = document.getElementById('btn-plan-avoidance');

    if (!container) return;
    if (btn) { btn.disabled = true; btn.innerHTML = 'Optimizing Maneuvers...'; }
    container.innerHTML = '<div style="padding:12px; color:var(--text-muted); font-size:12px;">Computing impulsive Gauss variations and re-propagating SGP4 trajectories...</div>';

    try {
        const url = `${API_BASE}/api/avoidance/plan?norad_a=${noradA}&norad_b=${noradB}&target_clearance_km=${clearance}&miss_threshold_km=${clearance}&delta_v_m_s=${dv}&dv_mag=${dv}`;
        const res = await fetch(url);
        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || errData.error || `HTTP ${res.status}`);
        }
        const data = await res.json();
        const plan = data.plan || data;
        const candidates = plan.candidates || [];

        if (!candidates || candidates.length === 0) {
            container.innerHTML = '<div style="padding:12px; color:var(--warning); font-size:12px;">No avoidance candidates calculated for this pair.</div>';
            return;
        }

        // plan.miss_threshold_km is not returned by the API — use the clearance value
        // captured from the form input above (variable `clearance`)
        const thresholdDisplay = (typeof plan.miss_threshold_km === 'number')
            ? plan.miss_threshold_km.toFixed(1)
            : clearance.toFixed(1);

        let html = `
            <div class="avoidance-summary-box">
                <div class="avoidance-summary-row">
                    <span>Baseline Miss Distance</span>
                    <strong style="color:#ff4d6a;">${plan.baseline_miss_distance_km != null ? plan.baseline_miss_distance_km.toFixed(3) + ' km' : '—'}</strong>
                </div>
                <div class="avoidance-summary-row">
                    <span>Required Clearance</span>
                    <strong style="color:var(--accent);">${thresholdDisplay} km</strong>
                </div>
                <div class="avoidance-summary-row">
                    <span>Baseline TCA</span>
                    <strong>${plan.baseline_tca_minutes != null ? plan.baseline_tca_minutes.toFixed(1) + ' min' : '—'}</strong>
                </div>
            </div>
            <div class="avoidance-candidates-title">CANDIDATE MANEUVERS (${plan.candidates.length})</div>
        `;

        // Safe numeric formatters - guard against undefined/null/NaN
        const fmtKm = (v) => (typeof v === 'number' && isFinite(v)) ? v.toFixed(2) + ' km' : 'N/A';
        const fmtMs = (v) => (typeof v === 'number' && isFinite(v)) ? v.toFixed(2) : '?';
        const fmtSign = (v) => (typeof v === 'number' && isFinite(v)) ? (v >= 0 ? '+' : '') + v.toFixed(2) + ' km' : '-';

        candidates.forEach((cand, idx) => {
            const isFeasible = cand.is_feasible !== undefined ? cand.is_feasible : cand.feasible;
            const badgeClass = isFeasible ? 'badge-low' : 'badge-critical';
            const badgeText = isFeasible ? 'FEASIBLE' : 'INSUFFICIENT';
            const dir = cand.maneuver_direction || cand.direction || 'prograde';
            // Use null-coalescing to try both API field name variants
            const postMiss = fmtKm(cand.after_miss_distance_km ?? cand.post_burn_miss_km);
            const deltaMiss = fmtSign(cand.miss_distance_improvement_km ?? cand.delta_miss_km);
            const leadTime = cand.maneuver_lead_time_minutes || cand.burn_lead_time_min || 15;

            const stratLabel = cand.strategy_name || dir.replace(/_/g, ' ');
            const clearsThreshold = cand.clears_threshold ?? cand.is_feasible;
            html += `
                <div class="candidate-card ${isFeasible ? 'candidate-feasible' : ''}" id="cand-card-${idx}">
                    <div class="candidate-header">
                        <span class="candidate-strategy-name">${stratLabel}</span>
                        <span class="badge ${badgeClass}">${badgeText}</span>
                    </div>
                    <div class="candidate-metric-grid">
                        <div class="candidate-metric-item">
                            <div class="candidate-metric-label">Delta-v</div>
                            <div class="candidate-metric-val">${fmtMs(cand.delta_v_m_s)} m/s</div>
                        </div>
                        <div class="candidate-metric-item">
                            <div class="candidate-metric-label">Post-Burn Miss</div>
                            <div class="candidate-metric-val" style="color:#00e5a0;">${postMiss}</div>
                        </div>
                        <div class="candidate-metric-item">
                            <div class="candidate-metric-label">Miss Gain</div>
                            <div class="candidate-metric-val" style="color:${(cand.miss_distance_improvement_km ?? 0) >= 0 ? '#00e5a0' : '#ffa64d'};">${deltaMiss}</div>
                        </div>
                        <div class="candidate-metric-item">
                            <div class="candidate-metric-label">Burn Advance</div>
                            <div class="candidate-metric-val">${(typeof leadTime === 'number' ? leadTime.toFixed(1) : leadTime)} min</div>
                        </div>
                    </div>
                    ${cand.feasibility_reasons && cand.feasibility_reasons.length ? `<div class="candidate-reasons">${cand.feasibility_reasons.slice(0,1).join('')}</div>` : ''}
                    <button class="action-btn btn-secondary" style="font-size:11px; padding:5px 8px; margin-top:2px;"
                            onclick="visualizeCandidateTrajectory('${noradA}', '${dir}', ${cand.delta_v_m_s})">
                        ↗ Show Post-Burn 3D Trajectory
                    </button>
                    <button class="action-btn btn-secondary" style="font-size:11px; padding:5px 8px; margin-top:4px; background:rgba(0,240,255,0.12); border-color:rgba(0,240,255,0.4); color:#00f0ff;"
                            onclick="simulateCandidateInSimulationView('${noradA}', '${noradB}', ${cand.delta_v_m_s}, '${dir}', ${thresholdDisplay});">
                        💫 Simulate Encounter & 3D Playback
                    </button>
                </div>
            `;
        });

        html += `
            <div class="avoidance-footnote">
                Maneuvers computed via impulsive Gauss equations and SGP4 re-propagation.
                Not an operationally validated mission assurance guarantee.
            </div>
        `;

        container.innerHTML = html;
    } catch (err) {
        container.innerHTML = `<div style="padding:12px; color:#ff4d6a; font-size:12px;">Failed to plan maneuvers: ${err.message}</div>`;
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = 'Plan Avoidance Maneuvers'; }
    }
}

async function visualizeCandidateTrajectory(noradId, direction, deltaVMs) {
    try {
        const url = `${API_BASE}/api/avoidance/trajectory?norad_id=${noradId}&direction=${direction}&delta_v_m_s=${deltaVMs}&dv_mag=${deltaVMs}&steps=180`;
        const res = await fetch(url);
        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || `HTTP ${res.status}`);
        }
        const data = await res.json();
        if (data.orbit_path && data.orbit_path.length > 0) {
            renderManeuverTrajectory(data.orbit_path, 0x00f0ff);
        }
    } catch (err) {
        console.error('Trajectory visualization error:', err);
        alert(`Could not fetch trajectory: ${err.message}`);
    }
}
// ============================================================================
// ── Machine Learning Risk Prediction ──
// ============================================================================
let mlModelMetadata = null;

async function loadMLModelInfo() {
    try {
        const res = await fetch(`${API_BASE}/api/v1/ml/model_info`);
        if (res.ok) {
            mlModelMetadata = await res.json();
            console.log('ML Model Metadata loaded:', mlModelMetadata);
        }
    } catch (err) {
        console.warn('ML Model Info fetch skipped:', err);
    }
}

async function runMLPrediction(customPayload = null) {
    const resultCard = document.getElementById('ml-result-display');
    const btn = document.getElementById('btn-predict-ml');

    let payload;
    if (customPayload) {
        payload = customPayload;
    } else {
        const timeToTca = parseFloat(document.getElementById('ml-time-tca')?.value || '1.2');
        const missDist = parseFloat(document.getElementById('ml-miss-dist')?.value || '320.0');
        const relSpeed = parseFloat(document.getElementById('ml-rel-speed')?.value || '14200.0');
        const objType = document.getElementById('ml-obj-type')?.value || 'DEBRIS';
        const mahalanobis = parseFloat(document.getElementById('ml-mahalanobis')?.value || '1.8');

        payload = {
            time_to_tca: timeToTca,
            time_to_tca_days: timeToTca,
            time_to_tca_hours: timeToTca,
            miss_distance: missDist,
            miss_distance_m: missDist,
            relative_speed: relSpeed,
            relative_speed_m_s: relSpeed,
            c_object_type: objType,
            secondary_object_type: objType,
            mahalanobis_distance: mahalanobis,
            mahalanobis: mahalanobis,
            features: {
                time_to_tca: timeToTca,
                time_to_tca_days: timeToTca,
                time_to_tca_hours: timeToTca,
                miss_distance: missDist,
                miss_distance_m: missDist,
                relative_speed: relSpeed,
                relative_speed_m_s: relSpeed,
                c_object_type: objType,
                secondary_object_type: objType,
                mahalanobis_distance: mahalanobis,
                mahalanobis: mahalanobis
            }
        };
    }

    if (btn) { btn.disabled = true; btn.innerHTML = 'Running Model Inference...'; }

    try {
        const res = await fetch(`${API_BASE}/api/v1/ml/predict_risk`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.detail || errData.error || `HTTP ${res.status}`);
        }

        const data = await res.json();
        const pred = data.prediction || data;

        if (resultCard) {
            resultCard.style.display = 'block';
            const isHigh = pred.is_high_risk !== undefined ? pred.is_high_risk : false;
            const badgeClass = isHigh ? 'badge-critical' : 'badge-low';
            const riskText = isHigh ? 'HIGH RISK' : 'LOW RISK';
            const predRisk = pred.predicted_risk_log10 !== undefined ? pred.predicted_risk_log10 : (pred.predicted_log10_risk !== undefined ? pred.predicted_log10_risk : -30.0);
            const probPct = pred.high_risk_probability !== undefined ? (pred.high_risk_probability * 100).toFixed(1) : '0.0';

            resultCard.innerHTML = `
                <div class="ml-result-header">
                    <span class="ml-result-title">ML Conjunction Risk</span>
                    <span class="ml-risk-badge ${isHigh ? 'high' : 'low'}">${riskText}</span>
                </div>
                <div class="ml-telemetry-grid">
                    <div class="ml-telemetry-item">
                        <div class="ml-telemetry-label">Predicted Risk (log10)</div>
                        <div class="ml-telemetry-value" style="color:#00e5a0;">${predRisk.toFixed(3)}</div>
                    </div>
                    <div class="ml-telemetry-item">
                        <div class="ml-telemetry-label">High-Risk Probability</div>
                        <div class="ml-telemetry-value" style="color:${isHigh ? '#ff4d6a' : 'var(--text-primary)'}">${probPct}%</div>
                    </div>
                    <div class="ml-telemetry-item">
                        <div class="ml-telemetry-label">Classification Threshold</div>
                        <div class="ml-telemetry-value">log10(R) &ge; &minus;6.0</div>
                    </div>
                    <div class="ml-telemetry-item">
                        <div class="ml-telemetry-label">Model Confidence</div>
                        <div class="ml-telemetry-value">${pred.confidence_level || 'Validated'}</div>
                    </div>
                </div>
                <div class="ml-input-summary">
                    <strong>Inputs:</strong> Miss ${payload.features.miss_distance_m} m &middot;
                    TCA ${payload.features.time_to_tca_hours} d &middot;
                    Speed ${(payload.features.relative_speed_m_s / 1000).toFixed(1)} km/s
                </div>
            `;
        }
    } catch (err) {
        if (resultCard) {
            resultCard.style.display = 'block';
            resultCard.innerHTML = `<div style="color:#ff4d6a; font-size:11px;">ML Prediction failed: ${err.message}</div>`;
        }
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = 'Predict Collision Risk'; }
    }
}

function onMLPresetChanged(presetKey) {
    const tcaInput = document.getElementById('ml-time-tca');
    const missInput = document.getElementById('ml-miss-dist');
    const speedInput = document.getElementById('ml-rel-speed');
    const typeInput = document.getElementById('ml-obj-type');
    const mahalInput = document.getElementById('ml-mahalanobis');

    if (presetKey === 'iss_debris') {
        if (tcaInput) tcaInput.value = '0.8';
        if (missInput) missInput.value = '180.0';
        if (speedInput) speedInput.value = '14800.0';
        if (typeInput) typeInput.value = 'DEBRIS';
        if (mahalInput) mahalInput.value = '1.2';
    } else if (presetKey === 'high_speed_graze') {
        if (tcaInput) tcaInput.value = '1.5';
        if (missInput) missInput.value = '420.0';
        if (speedInput) speedInput.value = '15300.0';
        if (typeInput) typeInput.value = 'DEBRIS';
        if (mahalInput) mahalInput.value = '2.1';
    } else if (presetKey === 'nominal_leo') {
        if (tcaInput) tcaInput.value = '5.2';
        if (missInput) missInput.value = '2450.0';
        if (speedInput) speedInput.value = '11200.0';
        if (typeInput) typeInput.value = 'PAYLOAD';
        if (mahalInput) mahalInput.value = '8.5';
    }
}
// ============================================================================
// DETAILS PANELS & INTEGRATED WORKFLOWS
// ============================================================================
function showSatelliteDetail(sat) {
    const panel = document.getElementById('detail-panel');
    if (!panel) return;

    panel.classList.remove('hidden');
    panel.innerHTML = `
        <div class="detail-header">
            <div>
                <div class="detail-title">${sat.name}</div>
                <div class="detail-subtitle">NORAD ID: ${sat.norad_id} &bull; INTDES: ${sat.intdes || 'N/A'}</div>
            </div>
            <button class="close-btn" onclick="closeDetailPanel()">&times;</button>
        </div>
        <div class="telemetry-grid">
            <div class="telemetry-item">
                <div class="telemetry-label">Altitude</div>
                <div class="telemetry-val">${sat.altitude_km ? sat.altitude_km.toFixed(1) + ' km' : 'LEO'}</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Speed</div>
                <div class="telemetry-val">${sat.velocity_kms ? sat.velocity_kms.toFixed(2) + ' km/s' : '7.67 km/s'}</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Inclination</div>
                <div class="telemetry-val">${sat.inclination_deg ? sat.inclination_deg.toFixed(1) + '°' : '51.6°'}</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Period</div>
                <div class="telemetry-val">${sat.period_min ? sat.period_min.toFixed(1) + ' min' : '92.8 min'}</div>
            </div>
        </div>
        <div style="margin-top:16px; display:flex; flex-direction:column; gap:8px;">
            <button class="action-btn btn-secondary" style="width:100%;" onclick="switchMode('avoidance'); document.getElementById('avoid-norad-a').value='${sat.norad_id}';">
                Plan Avoidance For This Satellite
            </button>
            <button class="action-btn btn-primary" style="width:100%; font-size:11px; background:linear-gradient(135deg, #00f0ff, #7928ca);" onclick="loadSimulationEncounter('${sat.norad_id}', '36086', 10.0);">
                💫 Simulate Collision Avoidance vs Debris
            </button>
        </div>
    `;
}

function showConjunctionDetail(conj) {
    const panel = document.getElementById('detail-panel');
    if (!panel) return;

    const sat1 = conj.norad_id_1 ?? conj.sat1_id ?? 'Unknown';
    const sat2 = conj.norad_id_2 ?? conj.sat2_id ?? 'Unknown';
    const name1 = conj.name_1 || `NORAD ${sat1}`;
    const name2 = conj.name_2 || `NORAD ${sat2}`;
    const missKm = (typeof (conj.miss_distance_km ?? conj.min_distance_km) === 'number')
        ? (conj.miss_distance_km ?? conj.min_distance_km)
        : 0.0;
    const tcaIso = conj.tca_utc || conj.tca_iso || (conj.tca_minutes_from_start != null ? `T+${conj.tca_minutes_from_start.toFixed(1)}m` : '-');
    const tcaHrs = conj.time_to_tca_hours ?? ((conj.tca_minutes_from_start != null) ? (conj.tca_minutes_from_start / 60.0) : null);

    panel.classList.remove('hidden');
    panel.innerHTML = `
        <div class="detail-header">
            <div>
                <div class="detail-title">Conjunction Encounter</div>
                <div class="detail-subtitle">${esc(name1)} (NORAD ${sat1}) vs ${esc(name2)} (NORAD ${sat2})</div>
            </div>
            <button class="close-btn" onclick="closeDetailPanel()">&times;</button>
        </div>
        <div class="telemetry-grid">
            <div class="telemetry-item">
                <div class="telemetry-label">Screening Miss Dist</div>
                <div class="telemetry-val" style="color:#ff4d6a;">${missKm.toFixed(2)} km</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Time to TCA</div>
                <div class="telemetry-val">${tcaHrs ? tcaHrs.toFixed(2) + ' hrs' : '-'}</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">TCA Epoch</div>
                <div class="telemetry-val" style="font-size:10px;">${tcaIso}</div>
            </div>
            <div class="telemetry-item">
                <div class="telemetry-label">Status</div>
                <div class="telemetry-val"><span class="badge badge-critical">CONJUNCTION</span></div>
            </div>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px; margin-top:14px;">
            <button class="action-btn btn-primary" style="font-size:11px; background:linear-gradient(135deg, #00f0ff, #7928ca);"
                    onclick="loadSimulationEncounter('${sat1}', '${sat2}', ${missKm});">
                🎮 Simulate Collision Avoidance
            </button>
            <button class="action-btn btn-secondary" id="btn-grid-refine" style="font-size:11px;" onclick="runGridRefinement('${sat1}', '${sat2}')">
                Run 0.01m Nested Grid Refinement
            </button>
            <button class="action-btn btn-secondary" style="font-size:11px;" onclick="switchMode('avoidance'); document.getElementById('avoid-norad-a').value='${sat1}'; document.getElementById('avoid-norad-b').value='${sat2}'; planAvoidanceManeuver('${sat1}', '${sat2}');">
                Plan Avoidance Maneuvers
            </button>
            <button class="action-btn btn-secondary" style="font-size:11px;" onclick="switchMode('ml_risk'); populateMLFromConjunction('${sat1}', '${sat2}', ${missKm}, ${tcaHrs || 1.5});">
                Run ML Risk Assessment
            </button>
        </div>
        <div id="refine-result-${sat1}-${sat2}" class="telemetry-grid" style="margin-top:12px;"></div>
    `;
}

function closeDetailPanel() {
    const panel = document.getElementById('detail-panel');
    if (panel) panel.classList.add('hidden');
}

function populateMLFromConjunction(sat1, sat2, missKm, tcaHrs) {
    const tcaInput = document.getElementById('ml-time-tca');
    const missInput = document.getElementById('ml-miss-dist');
    const speedInput = document.getElementById('ml-rel-speed');
    const mahalInput = document.getElementById('ml-mahalanobis');

    if (tcaInput) tcaInput.value = tcaHrs ? tcaHrs.toFixed(2) : '1.5';
    if (missInput) missInput.value = (missKm * 1000).toFixed(0);
    if (speedInput) speedInput.value = '13500.0';
    if (mahalInput) mahalInput.value = (missKm < 1.0) ? '1.5' : '4.2';

    runMLPrediction();
}

// ============================================================================
// MODE NAVIGATION & UI EVENT LISTENERS
// ============================================================================
function switchMode(targetMode) {
    currentMode = targetMode;

    document.querySelectorAll('.mode-tab').forEach(tab => {
        if (tab.getAttribute('data-mode') === targetMode) {
            tab.classList.add('active');
        } else {
            tab.classList.remove('active');
        }
    });

    const viewMap = {
        'tracker': 'view-tracker',
        'screening': 'view-screening',
        'avoidance': 'view-avoidance',
        'ml_risk': 'view-ml-risk',
        'simulation': 'view-simulation'
    };

    Object.keys(viewMap).forEach(mode => {
        const viewEl = document.getElementById(viewMap[mode]);
        if (viewEl) {
            if (mode === targetMode) {
                viewEl.classList.add('active');
            } else {
                viewEl.classList.remove('active');
            }
        }
    });

    // Control visibility of simulation playback bar and simulation circles
    const simPlayback = document.getElementById('sim-playback-bar');
    if (simPlayback) {
        if (targetMode === 'simulation' && currentSimData) {
            simPlayback.style.display = 'flex';
            if (simPrimaryCircle) simPrimaryCircle.visible = true;
            if (simSecondaryCircle) simSecondaryCircle.visible = true;
            if (simPrimaryNorad && satelliteModels.has(simPrimaryNorad)) {
                satelliteModels.get(simPrimaryNorad).visible = false;
            }
            if (simSecondaryNorad && satelliteModels.has(simSecondaryNorad)) {
                satelliteModels.get(simSecondaryNorad).visible = false;
            }
        } else if (targetMode !== 'simulation') {
            if (isSimPlaying) pauseSimPlayback();
            simPlayback.style.display = 'none';
            // When leaving simulation view, keep normal satellites visible and simulation circles hidden
            if (simPrimaryCircle) simPrimaryCircle.visible = false;
            if (simSecondaryCircle) simSecondaryCircle.visible = false;
            if (simPrimaryNorad && satelliteModels.has(simPrimaryNorad)) {
                satelliteModels.get(simPrimaryNorad).visible = true;
            }
            if (simSecondaryNorad && satelliteModels.has(simSecondaryNorad)) {
                satelliteModels.get(simSecondaryNorad).visible = true;
            }
        }
    }
}

// ============================================================================
// INTERACTIVE COLLISION AVOIDANCE SIMULATION & 3D PLAYBACK
// ============================================================================

let currentSimData = null;
let simFrames = [];
let simPlaybackIdx = 0;
let isSimPlaying = false;
let simPlaySpeed = 1;
let simPlayTimer = null;

// 3D Three.js Visual Objects for Simulation
let simPrimaryBaseLine = null;
let simPrimaryManLine = null;
let simSecondaryLine = null;
let simEncounterVectorLine = null;
let simPrimaryNorad = null;
let simSecondaryNorad = null;
let simPrimaryCircle = null;
let simSecondaryCircle = null;

function setSimSatellitesHighlighted(highlight) {
    if (simPrimaryNorad && satelliteModels.has(simPrimaryNorad)) {
        satelliteModels.get(simPrimaryNorad).userData.isSimHighlighted = !!highlight;
    }
    if (simSecondaryNorad && satelliteModels.has(simSecondaryNorad)) {
        satelliteModels.get(simSecondaryNorad).userData.isSimHighlighted = !!highlight;
    }
    if (simPrimaryCircle) {
        simPrimaryCircle.userData.isHighlighted = !!highlight;
    }
    if (simSecondaryCircle) {
        simSecondaryCircle.userData.isHighlighted = !!highlight;
    }
}

function createSimulationCircle(colorHex, labelText, noradId, subText) {
    const group = new THREE.Group();
    group.userData = {
        isSimCircle: true,
        norad_id: noradId,
        colorHex: colorHex
    };

    // 1. Center solid dot (high-contrast core)
    const coreGeo = new THREE.CircleGeometry(0.35, 32);
    const coreMat = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        side: THREE.DoubleSide,
        depthTest: false,
        transparent: true,
        opacity: 0.95
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    coreMesh.renderOrder = 998;
    group.add(coreMesh);

    // 2. Translucent inner circle disc
    const innerGeo = new THREE.CircleGeometry(0.85, 48);
    const innerMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.38,
        side: THREE.DoubleSide,
        depthTest: false,
        depthWrite: false
    });
    const innerMesh = new THREE.Mesh(innerGeo, innerMat);
    innerMesh.renderOrder = 997;
    group.add(innerMesh);

    // 3. Crisp, vibrant main circle ring border
    const ringGeo = new THREE.RingGeometry(0.82, 1.08, 48);
    const ringMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.95,
        depthTest: false
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.renderOrder = 999;
    group.add(ringMesh);

    // 4. Outer pulsing accent ring
    const pulseGeo = new THREE.RingGeometry(1.25, 1.45, 48);
    const pulseMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.65,
        depthTest: false,
        depthWrite: false
    });
    const pulseMesh = new THREE.Mesh(pulseGeo, pulseMat);
    pulseMesh.name = 'pulseRing';
    pulseMesh.renderOrder = 996;
    group.add(pulseMesh);

    // 5. Billboard text badge sprite above the circle
    try {
        const badgeCanvas = document.createElement('canvas');
        badgeCanvas.width = 256;
        badgeCanvas.height = 72;
        const ctx = badgeCanvas.getContext('2d');
        if (ctx) {
            ctx.fillStyle = 'rgba(6, 12, 24, 0.88)';
            ctx.strokeStyle = `#${colorHex.toString(16).padStart(6, '0')}`;
            ctx.lineWidth = 3;
            ctx.beginPath();
            if (ctx.roundRect) {
                ctx.roundRect(6, 6, 244, 60, 16);
            } else {
                ctx.rect(6, 6, 244, 60);
            }
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 22px "Inter", "Segoe UI", sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(labelText, 128, 25);

            if (subText) {
                ctx.fillStyle = `#${colorHex.toString(16).padStart(6, '0')}`;
                ctx.font = 'bold 15px "JetBrains Mono", monospace';
                ctx.fillText(subText, 128, 48);
            }

            const badgeTex = new THREE.CanvasTexture(badgeCanvas);
            badgeTex.minFilter = THREE.LinearFilter;
            const badgeMat = new THREE.SpriteMaterial({
                map: badgeTex,
                transparent: true,
                depthTest: false
            });
            const badgeSprite = new THREE.Sprite(badgeMat);
            badgeSprite.scale.set(3.6, 1.0, 1.0);
            badgeSprite.position.set(0, 1.9, 0);
            badgeSprite.renderOrder = 1000;
            group.add(badgeSprite);
        }
    } catch (e) {
        console.warn('Simulation circle badge creation error:', e);
    }

    // 6. Raycast collider for selection
    const colGeo = new THREE.SphereGeometry(1.6, 8, 8);
    const colMat = new THREE.MeshBasicMaterial({ visible: false });
    const collider = new THREE.Mesh(colGeo, colMat);
    collider.userData = {
        isCollider: true,
        isSimCircleCollider: true,
        norad_id: noradId
    };
    group.add(collider);
    satelliteColliders.push(collider);

    return group;
}

function removeSimulationCircles() {
    [simPrimaryCircle, simSecondaryCircle].forEach(circle => {
        if (!circle) return;
        scene.remove(circle);
        circle.traverse(child => {
            if (child.userData && child.userData.isCollider) {
                const idx = satelliteColliders.indexOf(child);
                if (idx !== -1) satelliteColliders.splice(idx, 1);
            }
            if (child.geometry) child.geometry.dispose();
            if (child.material) {
                if (Array.isArray(child.material)) {
                    child.material.forEach(m => {
                        if (m.map) m.map.dispose();
                        m.dispose();
                    });
                } else {
                    if (child.material.map) child.material.map.dispose();
                    child.material.dispose();
                }
            }
        });
    });
    simPrimaryCircle = null;
    simSecondaryCircle = null;
}

async function loadSimulationScenarios() {
    const select = document.getElementById('sim-scenario-select');
    if (!select) return;

    try {
        const res = await fetch(`${API_BASE}/api/simulation/scenarios`);
        if (!res.ok) return;
        const data = await res.json();
        const synthetics = data.synthetic_scenarios || [];
        const recent = data.recent_alerts || [];

        let html = '';
        synthetics.forEach(s => {
            html += `<option value="${s.id}">${s.label || s.title}</option>`;
        });

        if (recent.length > 0) {
            html += `<optgroup label="Recent Screening Alerts">`;
            recent.forEach(a => {
                html += `<option value="alert_${a.norad_a}_${a.norad_b}">[ALERT] ${a.name_a} vs ${a.name_b} (${a.miss_distance_km.toFixed(1)} km)</option>`;
            });
            html += `</optgroup>`;
        }

        html += `<option value="custom">Custom Catalog NORAD Pair</option>`;
        select.innerHTML = html;
    } catch (err) {
        console.warn('Failed to fetch simulation scenarios:', err);
    }
}

function clearSimulationVisuals() {
    if (isSimPlaying) pauseSimPlayback();
    setSimSatellitesHighlighted(false);

    // Restore original positions/rotations and restore visibility of normal satellites
    [simPrimaryNorad, simSecondaryNorad].forEach(noradId => {
        if (!noradId) return;
        const model = satelliteModels.get(noradId);
        if (model) {
            model.visible = true; // Restore normal satellite visibility
            model.userData.isSimActive = false;
            model.userData.isSimHighlighted = false;
            if (model.userData.isSimCreated) {
                scene.remove(model);
                satelliteModels.delete(noradId);
            } else if (model.userData.originalSimPos) {
                model.position.copy(model.userData.originalSimPos);
                if (model.userData.originalSimRot) {
                    model.quaternion.copy(model.userData.originalSimRot);
                }
                delete model.userData.originalSimPos;
                delete model.userData.originalSimRot;
            }
        }
    });

    removeSimulationCircles();

    simPrimaryNorad = null;
    simSecondaryNorad = null;

    if (simPrimaryBaseLine) {
        scene.remove(simPrimaryBaseLine);
        if (simPrimaryBaseLine.geometry) simPrimaryBaseLine.geometry.dispose();
        if (simPrimaryBaseLine.material) simPrimaryBaseLine.material.dispose();
        simPrimaryBaseLine = null;
    }
    if (simPrimaryManLine) {
        scene.remove(simPrimaryManLine);
        if (simPrimaryManLine.geometry) simPrimaryManLine.geometry.dispose();
        if (simPrimaryManLine.material) simPrimaryManLine.material.dispose();
        simPrimaryManLine = null;
    }
    if (simSecondaryLine) {
        scene.remove(simSecondaryLine);
        if (simSecondaryLine.geometry) simSecondaryLine.geometry.dispose();
        if (simSecondaryLine.material) simSecondaryLine.material.dispose();
        simSecondaryLine = null;
    }
    if (simEncounterVectorLine) {
        scene.remove(simEncounterVectorLine);
        if (simEncounterVectorLine.geometry) simEncounterVectorLine.geometry.dispose();
        if (simEncounterVectorLine.material) simEncounterVectorLine.material.dispose();
        simEncounterVectorLine = null;
    }
}

function buildSimulationVisuals(simData) {
    clearSimulationVisuals();
    clearConjunctionOverlay();
    clearManeuverTrajectory();

    const frames = simData.telemetry_frames || [];
    if (!frames.length) return;

    // Identify participants
    const participants = simData.participants || {};
    simPrimaryNorad = participants.primary?.norad_id ?? simData.norad_a;
    simSecondaryNorad = participants.secondary?.norad_id ?? simData.norad_b;

    // Ensure 3D spacecraft models exist for both participants
    ensureSatelliteTemplates();

    [
        { norad: simPrimaryNorad, meta: participants.primary, isStation: (simPrimaryNorad === 25544) || (participants.primary?.source === 'stations') },
        { norad: simSecondaryNorad, meta: participants.secondary, isStation: (simSecondaryNorad === 25544) || (participants.secondary?.source === 'stations') }
    ].forEach(({ norad, meta, isStation }) => {
        if (!norad) return;
        let model = satelliteModels.get(norad);
        if (!model) {
            const template = isStation ? stationTemplate : satTemplate;
            model = template.clone();
            model.userData = {
                norad_id: norad,
                name: meta?.name || `NORAD ${norad}`,
                isStation: isStation,
                isSimCreated: true,
                isSimActive: true
            };
            model.traverse(child => {
                if (child.userData && child.userData.isCollider) {
                    child.userData.norad_id = norad;
                    satelliteColliders.push(child);
                }
            });
            scene.add(model);
            satelliteModels.set(norad, model);
        } else {
            if (!model.userData.originalSimPos) {
                model.userData.originalSimPos = model.position.clone();
                model.userData.originalSimRot = model.quaternion.clone();
            }
            model.userData.isSimActive = true;
        }

        // HIDE satellite model during simulation — only show the two circles!
        model.visible = false;
    });

    const basePts = [];
    const manPts = [];
    const secPts = [];

    frames.forEach(f => {
        basePts.push(ecefToThree(f.prim_base[0], f.prim_base[1], f.prim_base[2]));
        manPts.push(ecefToThree(f.prim_man[0], f.prim_man[1], f.prim_man[2]));
        secPts.push(ecefToThree(f.sec[0], f.sec[1], f.sec[2]));
    });

    // Create the two easily visible simulation circles (Electric Cyan for primary, Warning Amber for secondary)
    const primName = participants.primary?.name || `NORAD ${simPrimaryNorad}`;
    const secName = participants.secondary?.name || `NORAD ${simSecondaryNorad}`;
    simPrimaryCircle = createSimulationCircle(0x00f0ff, 'PRIMARY', simPrimaryNorad, primName.length > 18 ? primName.slice(0, 16) + '..' : primName);
    simSecondaryCircle = createSimulationCircle(0xffaa22, 'SECONDARY', simSecondaryNorad, secName.length > 18 ? secName.slice(0, 16) + '..' : secName);

    if (manPts.length > 0) simPrimaryCircle.position.copy(manPts[0]);
    if (secPts.length > 0) simSecondaryCircle.position.copy(secPts[0]);

    scene.add(simPrimaryCircle);
    scene.add(simSecondaryCircle);

    // 1. Trajectory Curves
    // Baseline primary trajectory (dim indigo)
    const baseGeo = new THREE.BufferGeometry().setFromPoints(basePts);
    const baseMat = new THREE.LineBasicMaterial({
        color: 0x4a6fa5,
        transparent: true,
        opacity: 0.55,
        linewidth: 1
    });
    simPrimaryBaseLine = new THREE.Line(baseGeo, baseMat);
    scene.add(simPrimaryBaseLine);

    // Maneuvered primary trajectory (electric cyan)
    const manGeo = new THREE.BufferGeometry().setFromPoints(manPts);
    const manMat = new THREE.LineBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.95,
        linewidth: 2
    });
    simPrimaryManLine = new THREE.Line(manGeo, manMat);
    scene.add(simPrimaryManLine);

    // Secondary trajectory (amber/warning)
    const secGeo = new THREE.BufferGeometry().setFromPoints(secPts);
    const secMat = new THREE.LineBasicMaterial({
        color: 0xffaa22,
        transparent: true,
        opacity: 0.90,
        linewidth: 2
    });
    simSecondaryLine = new THREE.Line(secGeo, secMat);
    scene.add(simSecondaryLine);

    // 2. Separation / Encounter Vector Line between maneuvering primary and secondary
    const vecGeo = new THREE.BufferGeometry().setFromPoints([manPts[0], secPts[0]]);
    const vecMat = new THREE.LineDashedMaterial({
        color: 0xff3366,
        dashSize: 0.05,
        gapSize: 0.03,
        linewidth: 1
    });
    simEncounterVectorLine = new THREE.Line(vecGeo, vecMat);
    simEncounterVectorLine.computeLineDistances();
    scene.add(simEncounterVectorLine);

    // Smoothly frame camera on the starting satellites and encounter geometry
    if (camera && controls && manPts.length > 0) {
        const p0 = manPts[0];
        const s0 = (secPts.length > 0) ? secPts[0] : p0;
        const startMid = p0.clone().add(s0).multiplyScalar(0.5);
        controls.target.copy(startMid);
        const viewDir = startMid.clone().normalize();
        camera.position.copy(startMid).add(viewDir.multiplyScalar(1.5)).add(new THREE.Vector3(0.2, 0.3, 0.3));
        controls.update();
    }
}

function renderSimulationFrame(idx) {
    if (!simFrames || !simFrames.length) return;
    idx = Math.max(0, Math.min(idx, simFrames.length - 1));
    simPlaybackIdx = idx;

    const f = simFrames[idx];
    const pBase = ecefToThree(f.prim_base[0], f.prim_base[1], f.prim_base[2]);
    const pMan = ecefToThree(f.prim_man[0], f.prim_man[1], f.prim_man[2]);
    const pSec = ecefToThree(f.sec[0], f.sec[1], f.sec[2]);

    // 1. Move primary satellite object along post-burn trajectory (keep 3D model hidden during simulation)
    if (simPrimaryNorad && satelliteModels.has(simPrimaryNorad)) {
        const primModel = satelliteModels.get(simPrimaryNorad);
        primModel.position.copy(pMan);
        primModel.visible = false;

        // Forward velocity tangent from trajectory
        let vel;
        if (idx < simFrames.length - 1) {
            const nextP = ecefToThree(simFrames[idx + 1].prim_man[0], simFrames[idx + 1].prim_man[1], simFrames[idx + 1].prim_man[2]);
            vel = nextP.clone().sub(pMan).normalize();
        } else if (idx > 0) {
            const prevP = ecefToThree(simFrames[idx - 1].prim_man[0], simFrames[idx - 1].prim_man[1], simFrames[idx - 1].prim_man[2]);
            vel = pMan.clone().sub(prevP).normalize();
        } else {
            vel = new THREE.Vector3(0, 1, 0);
        }

        const nadir = pMan.clone().negate().normalize();
        const cross = new THREE.Vector3().crossVectors(nadir, vel).normalize();
        vel = new THREE.Vector3().crossVectors(cross, nadir).normalize();
        const mat = new THREE.Matrix4().makeBasis(cross, nadir.clone().negate(), vel);
        primModel.quaternion.setFromRotationMatrix(mat);
    }

    // 2. Move secondary satellite object along its trajectory (keep 3D model hidden during simulation)
    if (simSecondaryNorad && satelliteModels.has(simSecondaryNorad)) {
        const secModel = satelliteModels.get(simSecondaryNorad);
        secModel.position.copy(pSec);
        secModel.visible = false;

        let vel;
        if (idx < simFrames.length - 1) {
            const nextP = ecefToThree(simFrames[idx + 1].sec[0], simFrames[idx + 1].sec[1], simFrames[idx + 1].sec[2]);
            vel = nextP.clone().sub(pSec).normalize();
        } else if (idx > 0) {
            const prevP = ecefToThree(simFrames[idx - 1].sec[0], simFrames[idx - 1].sec[1], simFrames[idx - 1].sec[2]);
            vel = pSec.clone().sub(prevP).normalize();
        } else {
            vel = new THREE.Vector3(0, 1, 0);
        }

        const nadir = pSec.clone().negate().normalize();
        const cross = new THREE.Vector3().crossVectors(nadir, vel).normalize();
        vel = new THREE.Vector3().crossVectors(cross, nadir).normalize();
        const mat = new THREE.Matrix4().makeBasis(cross, nadir.clone().negate(), vel);
        secModel.quaternion.setFromRotationMatrix(mat);
    }

    // 3. Move the two high-visibility simulation circles in real time
    if (simPrimaryCircle) {
        simPrimaryCircle.position.copy(pMan);
        simPrimaryCircle.visible = true;
    }
    if (simSecondaryCircle) {
        simSecondaryCircle.position.copy(pSec);
        simSecondaryCircle.visible = true;
    }

    // 4. Update separation vector dashed line directly between the two circles
    if (simEncounterVectorLine) {
        const posAttr = simEncounterVectorLine.geometry.attributes.position;
        if (posAttr) {
            posAttr.setXYZ(0, pMan.x, pMan.y, pMan.z);
            posAttr.setXYZ(1, pSec.x, pSec.y, pSec.z);
            posAttr.needsUpdate = true;
            simEncounterVectorLine.computeLineDistances();
        }
    }

    // Update Playback UI
    const scrubber = document.getElementById('sim-scrubber');
    if (scrubber) {
        scrubber.value = ((idx / (simFrames.length - 1)) * 100).toFixed(1);
    }

    const timeLabel = document.getElementById('sim-time-label');
    const horizon = currentSimData ? currentSimData.metadata.horizon_minutes : 90.0;
    const utcStr = f.utc || f.timestamp || '';
    if (timeLabel) {
        timeLabel.textContent = `T+${f.t_min.toFixed(1)} / T+${horizon.toFixed(0)} min (${utcStr ? utcStr.slice(11, 19) : ''} UTC)`;
    }

    const burnPill = document.getElementById('sim-burn-indicator');
    if (burnPill) {
        if (f.is_burn_active || f.burn_active) {
            burnPill.className = 'sim-burn-pill burn-active';
            burnPill.textContent = '🔥 ACTIVE IMPULSE BURN';
        } else {
            burnPill.className = 'sim-burn-pill';
            const burnEpoch = currentSimData?.maneuver_applied?.burn_epoch_minutes ?? 0;
            burnPill.textContent = (f.t_min < burnEpoch) ? 'Pre-Burn Coast' : 'Post-Burn Trajectory';
        }
    }

    const sepBaseEl = document.getElementById('sim-strip-sep-base');
    if (sepBaseEl) sepBaseEl.textContent = `${f.sep_base_km.toFixed(2)} km`;

    const sepManEl = document.getElementById('sim-strip-sep-man');
    if (sepManEl) sepManEl.textContent = `${f.sep_man_km.toFixed(2)} km`;
}

function startSimPlayback() {
    if (isSimPlaying || !simFrames.length) return;
    isSimPlaying = true;
    setSimSatellitesHighlighted(true);
    const playBtn = document.getElementById('sim-play-pause-btn');
    if (playBtn) playBtn.textContent = '⏸';

    clearInterval(simPlayTimer);
    simPlayTimer = setInterval(() => {
        if (simPlaybackIdx >= simFrames.length - 1) {
            pauseSimPlayback();
            return;
        }
        simPlaybackIdx = Math.min(simPlaybackIdx + 1, simFrames.length - 1);
        renderSimulationFrame(simPlaybackIdx);
    }, Math.max(25, Math.floor(100 / simPlaySpeed)));
}

function pauseSimPlayback() {
    isSimPlaying = false;
    setSimSatellitesHighlighted(false);
    clearInterval(simPlayTimer);
    const playBtn = document.getElementById('sim-play-pause-btn');
    if (playBtn) playBtn.textContent = '▶';
}

function toggleSimPlayback() {
    if (isSimPlaying) pauseSimPlayback();
    else {
        if (simPlaybackIdx >= simFrames.length - 1) simPlaybackIdx = 0;
        startSimPlayback();
    }
}

function resetSimPlayback() {
    pauseSimPlayback();
    setSimSatellitesHighlighted(false);
    simPlaybackIdx = 0;
    renderSimulationFrame(0);
}

function seekSimPlayback(pct) {
    if (!simFrames.length) return;
    const idx = Math.round((pct / 100) * (simFrames.length - 1));
    renderSimulationFrame(idx);
}

function setSimSpeed(speed) {
    simPlaySpeed = speed;
    document.querySelectorAll('.sim-speed-btn').forEach(btn => {
        btn.classList.toggle('active', parseInt(btn.dataset.speed, 10) === speed);
    });
    if (isSimPlaying) {
        pauseSimPlayback();
        startSimPlayback();
    }
}

function loadSimulationEncounter(sat1, sat2, missKm) {
    switchMode('simulation');
    const select = document.getElementById('sim-scenario-select');
    const customDiv = document.getElementById('sim-custom-norads');
    const noradAInput = document.getElementById('sim-norad-a');
    const noradBInput = document.getElementById('sim-norad-b');
    const clrInput = document.getElementById('sim-clearance');

    if (select) select.value = 'custom';
    if (customDiv) customDiv.style.display = 'flex';
    if (noradAInput) noradAInput.value = sat1;
    if (noradBInput) noradBInput.value = sat2;
    if (clrInput && typeof missKm === 'number') clrInput.value = Math.max(10.0, Math.round(missKm * 2)).toFixed(1);

    runSimulation();
}

function simulateCandidateInSimulationView(noradA, noradB, dv, direction, clearance) {
    switchMode('simulation');
    const select = document.getElementById('sim-scenario-select');
    const customDiv = document.getElementById('sim-custom-norads');
    const noradAInput = document.getElementById('sim-norad-a');
    const noradBInput = document.getElementById('sim-norad-b');
    const dvInput = document.getElementById('sim-dv');
    const dirSelect = document.getElementById('sim-direction');
    const clrInput = document.getElementById('sim-clearance');

    if (select) select.value = 'custom';
    if (customDiv) customDiv.style.display = 'flex';
    if (noradAInput) noradAInput.value = noradA;
    if (noradBInput) noradBInput.value = noradB;
    if (dvInput && typeof dv === 'number') dvInput.value = dv.toFixed(2);
    if (dirSelect && direction) {
        let d = direction.toLowerCase();
        if (d.includes('prograde')) d = 'prograde';
        else if (d.includes('retrograde')) d = 'retrograde';
        else if (d.includes('north') || d.includes('pos_cross')) d = 'cross_track_north';
        else if (d.includes('south') || d.includes('neg_cross')) d = 'cross_track_south';
        else if (d.includes('out') || d.includes('pos_rad')) d = 'radial_out';
        else if (d.includes('in') || d.includes('neg_rad')) d = 'radial_in';
        dirSelect.value = d;
    }
    if (clrInput && clearance != null) clrInput.value = parseFloat(clearance).toFixed(1);

    runSimulation();
}

async function runSimulation() {
    const scenSelect = document.getElementById('sim-scenario-select');
    const selectedVal = scenSelect ? scenSelect.value : 'SYNTHETIC_LEO_CROSSING';
    const dv = parseFloat(document.getElementById('sim-dv')?.value || '0.8');
    const direction = document.getElementById('sim-direction')?.value || 'prograde';
    const clearance = parseFloat(document.getElementById('sim-clearance')?.value || '10.0');
    const horizon = parseFloat(document.getElementById('sim-horizon')?.value || '90.0');
    const step = parseFloat(document.getElementById('sim-step')?.value || '30.0');

    const btn = document.getElementById('btn-run-simulation');
    const resultsContainer = document.getElementById('sim-results-card');

    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '⚙️ Propagating SGP4 Trajectories...';
    }

    if (resultsContainer) {
        resultsContainer.style.display = 'block';
        resultsContainer.innerHTML = '<div style="padding:14px; color:var(--text-muted); font-size:12px;">Propagating orbital states, computing Gauss variations, and re-evaluating closest approach...</div>';
    }

    const payload = {
        delta_v_m_s: dv,
        dv_mag: dv,
        direction: direction,
        target_clearance_km: clearance,
        miss_threshold_km: clearance,
        horizon_minutes: horizon,
        time_step_seconds: step,
    };

    if (selectedVal === 'custom') {
        const noradA = parseInt(document.getElementById('sim-norad-a')?.value || '25544', 10);
        const noradB = parseInt(document.getElementById('sim-norad-b')?.value || '36086', 10);
        payload.norad_a = noradA;
        payload.norad_b = noradB;
    } else if (selectedVal.startsWith('alert_')) {
        const parts = selectedVal.split('_');
        payload.norad_a = parseInt(parts[1], 10);
        payload.norad_b = parseInt(parts[2], 10);
    } else {
        payload.scenario_id = selectedVal;
    }

    try {
        const res = await fetch(`${API_BASE}/api/simulation/run`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            const errJson = await res.json().catch(() => ({}));
            throw new Error(errJson.error || errJson.detail || `HTTP ${res.status}`);
        }

        const simData = await res.json();
        currentSimData = simData;
        simFrames = simData.telemetry_frames || [];

        // Render Results Card
        const init = simData.initial_encounter;
        const post = simData.post_maneuver_encounter;
        const man = simData.maneuver_applied;
        const collat = simData.collateral_screening;
        const participants = simData.participants;
        const cleared = post.target_clearance_achieved;
        const margin = post.clearance_margin_km;

        let resultsHtml = `
            <div class="sim-clearance-banner ${cleared ? 'cleared' : 'failed'}">
                <span>${cleared ? '🎯 TARGET CLEARANCE ACHIEVED' : '⚠️ TARGET CLEARANCE DEFICIT'}</span>
                <span>Margin: ${margin >= 0 ? '+' : ''}${margin.toFixed(2)} km</span>
            </div>

            <div class="sim-card-section">
                <div class="sim-card-title">
                    <span>Encounter Geometry</span>
                    <span style="font-size:10px; color:var(--text-muted);">${simData.scenario_info.is_synthetic ? '[SYNTHETIC_DEMO]' : '[CATALOG]'}</span>
                </div>
                <div class="sim-metric-row">
                    <span>Primary Object:</span>
                    <strong>${esc(participants.primary.name)} (${participants.primary.norad_id})</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Secondary Object:</span>
                    <strong>${esc(participants.secondary.name)} (${participants.secondary.norad_id})</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Unmaneuvered Miss:</span>
                    <strong style="color:#ff4d6a;">${init.miss_distance_km.toFixed(3)} km</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Post-Burn Miss:</span>
                    <strong style="color:#00e5a0;">${post.miss_distance_km.toFixed(3)} km</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Miss Improvement (Δ Miss):</span>
                    <strong style="color:${post.miss_distance_improvement_km >= 0 ? '#00e5a0' : '#ff4d6a'};">
                        ${post.miss_distance_improvement_km >= 0 ? '+' : ''}${post.miss_distance_improvement_km.toFixed(3)} km
                    </strong>
                </div>
                <div class="sim-metric-row">
                    <span>TCA Shift:</span>
                    <strong>${(post.tca_shift_seconds >= 0 ? '+' : '')}${post.tca_shift_seconds.toFixed(2)} s</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Relative Crossing Speed:</span>
                    <strong>${init.relative_speed_km_s.toFixed(2)} km/s</strong>
                </div>
            </div>

            <div class="sim-card-section">
                <div class="sim-card-title">Maneuver Execution Specifics</div>
                <div class="sim-metric-row">
                    <span>Strategy:</span>
                    <strong style="text-transform:capitalize;">${man.direction.replace(/_/g, ' ')}</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Burn Epoch:</span>
                    <strong>T+${man.burn_epoch_minutes.toFixed(1)} min (${man.burn_epoch_utc.slice(11, 19)} UTC)</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Delta-v (RTN m/s):</span>
                    <strong>[${man.delta_v_rtn_m_s.join(', ')}]</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Semi-Major Axis Change (Δa):</span>
                    <strong>${man.semi_major_axis_change_m >= 0 ? '+' : ''}${man.semi_major_axis_change_m.toFixed(1)} m</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Orbital Period Change (ΔP):</span>
                    <strong>${man.orbital_period_change_s >= 0 ? '+' : ''}${man.orbital_period_change_s.toFixed(2)} s</strong>
                </div>
            </div>

            <div class="sim-card-section">
                <div class="sim-card-title">Collateral Conjunction Screening</div>
                <div class="sim-metric-row">
                    <span>Catalog Scope Screened:</span>
                    <strong>${collat.catalog_objects_screened} objects</strong>
                </div>
                <div class="sim-metric-row">
                    <span>Collateral Alerts Detected:</span>
                    <strong style="color:${((collat.alerts_detected_count ?? collat.collateral_conjunctions_detected ?? 0) === 0) ? '#00e5a0' : '#ffaa22'};">
                        ${collat.alerts_detected_count ?? collat.collateral_conjunctions_detected ?? 0} alerts
                    </strong>
                </div>
                <div class="sim-metric-row">
                    <span>Screening Threshold:</span>
                    <strong>${collat.screening_threshold_km.toFixed(1)} km</strong>
                </div>
            </div>

            <div class="sim-disclaimer-box">
                ${esc(simData.disclaimer || 'Maneuver trajectory computed using SGP4 Brouwer/Lyddane perturbations and Gauss Variational Equations. ML risk score indicates relative geometry risk, not calibrated flight-ready collision probability.')}
            </div>
        `;
        resultsContainer.innerHTML = resultsHtml;

        // Build 3D visuals
        buildSimulationVisuals(simData);

        // Show playback bar and start
        const playbackBar = document.getElementById('sim-playback-bar');
        if (playbackBar) playbackBar.style.display = 'flex';

        const goalEl = document.getElementById('sim-strip-goal');
        if (goalEl) goalEl.textContent = `${clearance.toFixed(1)} km`;

        const tcaEl = document.getElementById('sim-strip-tca');
        if (tcaEl) tcaEl.textContent = `T+${init.tca_minutes.toFixed(1)}m`;

        resetSimPlayback();
        startSimPlayback();

    } catch (err) {
        if (resultsContainer) {
            resultsContainer.innerHTML = `
                <div style="padding:12px; border-radius:6px; background:rgba(255,77,106,0.15); border:1px solid #ff4d6a; color:#ff4d6a; font-size:12px;">
                    <strong>Simulation Error:</strong> ${esc(err.message)}
                </div>
            `;
        }
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '💫 Run Orbital Simulation';
        }
    }
}

function setupUIListeners() {
    document.querySelectorAll('.mode-tab').forEach(tab => {
        tab.addEventListener('click', (e) => {
            const mode = e.currentTarget.getAttribute('data-mode');
            if (mode) switchMode(mode);
        });
    });

    document.querySelectorAll('.filter-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.filter-tab').forEach(x => x.classList.remove('active'));
            tab.classList.add('active');
            sourceFilter = tab.dataset.filter || 'all';
            updateSatList();
        });
    });

    const searchInput = document.getElementById('search-input');
    if (searchInput) {
        let t = null;
        searchInput.addEventListener('input', (e) => {
            clearTimeout(t);
            t = setTimeout(() => {
                searchQuery = e.target.value;
                updateSatList();
            }, 150);
        });
    }

    const screenBtn = document.getElementById('btn-run-screen');
    if (screenBtn) {
        screenBtn.addEventListener('click', () => {
            const th = parseFloat(document.getElementById('screen-threshold')?.value || '50.0');
            const hz = parseFloat(document.getElementById('screen-horizon')?.value || '3.0');
            runScreening(th, hz);
        });
    }

    const avoidBtn = document.getElementById('btn-plan-avoidance');
    if (avoidBtn) {
        avoidBtn.addEventListener('click', () => {
            planAvoidanceManeuver();
        });
    }

    const mlBtn = document.getElementById('btn-predict-ml');
    if (mlBtn) {
        mlBtn.addEventListener('click', () => {
            runMLPrediction();
        });
    }

    const mlPresetSelect = document.getElementById('ml-preset');
    if (mlPresetSelect) {
        mlPresetSelect.addEventListener('change', (e) => {
            onMLPresetChanged(e.target.value);
        });
    }

    const simRunBtn = document.getElementById('btn-run-simulation');
    if (simRunBtn) {
        simRunBtn.addEventListener('click', runSimulation);
    }

    const simScenarioSelect = document.getElementById('sim-scenario-select');
    if (simScenarioSelect) {
        simScenarioSelect.addEventListener('change', (e) => {
            const customDiv = document.getElementById('sim-custom-norads');
            if (customDiv) {
                customDiv.style.display = (e.target.value === 'custom') ? 'flex' : 'none';
            }
        });
    }

    // 3D Simulation Playback Control Listeners
    const simPlayBtn = document.getElementById('sim-play-pause-btn');
    if (simPlayBtn) simPlayBtn.addEventListener('click', toggleSimPlayback);

    const simResetBtn = document.getElementById('sim-reset-btn');
    if (simResetBtn) simResetBtn.addEventListener('click', resetSimPlayback);

    const simScrubber = document.getElementById('sim-scrubber');
    if (simScrubber) {
        simScrubber.addEventListener('input', (e) => {
            seekSimPlayback(parseFloat(e.target.value));
        });
    }

    document.querySelectorAll('.sim-speed-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const spd = parseInt(e.currentTarget.dataset.speed, 10);
            if (spd) setSimSpeed(spd);
        });
    });

    const resetCamBtn = document.getElementById('btn-reset-cam');
    if (resetCamBtn) {
        resetCamBtn.addEventListener('click', () => {
            if (camera && controls) {
                camera.position.set(0, 1.5, 3.2);
                controls.target.set(0, 0, 0);
                controls.update();
            }
        });
    }

    const clearSceneBtn = document.getElementById('btn-clear-scene');
    if (clearSceneBtn) {
        clearSceneBtn.addEventListener('click', () => {
            clearConjunctionOverlay();
            clearManeuverTrajectory();
            clearSimulationVisuals();
            const playbackBar = document.getElementById('sim-playback-bar');
            if (playbackBar) playbackBar.style.display = 'none';
            closeDetailPanel();
        });
    }

    if (renderer && renderer.domElement) {
        renderer.domElement.addEventListener('click', onCanvasClick);
    }
}

function onCanvasClick(event) {
    if (!camera || !scene) return;

    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);

    // 1. Raycast against 3D spacecraft collider meshes
    if (satelliteColliders && satelliteColliders.length > 0) {
        const hits = raycaster.intersectObjects(satelliteColliders, false);
        if (hits.length > 0) {
            const norad = hits[0].object.userData.norad_id;
            if (norad) {
                selectSat(norad);
                return;
            }
        }
    }

    // 2. Compatibility fallback to point cloud if available
    if (satPoints) {
        const intersects = raycaster.intersectObject(satPoints);
        if (intersects.length > 0) {
            const idx = intersects[0].index;
            const valid = positions.filter(p => !p.error);
            const posObj = valid[idx];
            if (posObj) {
                selectSat(posObj.norad_id);
            }
        }
    }
}

// Global exposure for onclick handlers
window.switchMode = switchMode;
window.planAvoidanceManeuver = planAvoidanceManeuver;
window.visualizeCandidateTrajectory = visualizeCandidateTrajectory;
window.runGridRefinement = runGridRefinement;
window.selectConjunction = selectConjunction;
window.closeDetailPanel = closeDetailPanel;
window.showConjunctionDetail = showConjunctionDetail;
window.showSatelliteDetail = showSatelliteDetail;
window.populateMLFromConjunction = populateMLFromConjunction;

window.runSimulation = runSimulation;
window.loadSimulationEncounter = loadSimulationEncounter;
window.simulateCandidateInSimulationView = simulateCandidateInSimulationView;
window.toggleSimPlayback = toggleSimPlayback;
window.resetSimPlayback = resetSimPlayback;
window.seekSimPlayback = seekSimPlayback;
window.setSimSpeed = setSimSpeed;

window.selectSat = selectSat;
window.deselectSat = deselectSat;

// Bootstrapping
window.addEventListener('DOMContentLoaded', init);






