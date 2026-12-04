import * as Utils from './js/utils.js';
import { Locales } from './js/locales.js';
import { makeSvg, renderCpSvg, renderPackingSvg, renderFoldSvg, renderGraphSvg, renderHeatSvg, transformX, transformY, fitScale } from './js/renderers.js';
import { renderReferenceWorkspace } from './js/refs.js';

const SVGSIZE = 300;

// --- Global UI & Modal Wiring ---
const themeToggleBtn = document.getElementById("themeToggleBtn");
const donateBtn = document.getElementById("donateBtn");
const discordBtn = document.getElementById("discordBtn");
const languageBtn = document.getElementById("languageBtn");
const shareBtn = document.getElementById("sharebtn");

const donateModal = document.getElementById("donateModal");
const discordModal = document.getElementById("discordModal");
const languageModal = document.getElementById("languageModal");
const shareModal = document.getElementById("shareModal");

// ==========================================
// i18n Dictionary Setup
// ==========================================
let currentLang = localStorage.getItem('explori_lang') || 'en';

const langButtons = document.querySelectorAll('.lang-btn');
if (langButtons.length > 0) {
  langButtons.forEach(btn => {
    btn.addEventListener('click', (e) => {
      const selectedLang = e.currentTarget.getAttribute('data-lang');
      applyLanguage(selectedLang);
      document.getElementById('languageModal').classList.add('hidden');
    });
  });
}
export function applyLanguage(lang) {
  console.log("changing language")
  // Check if the language exists AND actually has translations inside it
  if (!Locales[lang] || Object.keys(Locales[lang]).length === 0) {
    console.warn(`[i18n] Language '${lang}' is empty or missing. Falling back to English.`);
    lang = 'en'; 
  }
  
  currentLang = lang;
  localStorage.setItem('explori_lang', lang);

  const dict = Locales[lang];

  // 1. Update standard text content
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    if (dict[key]) el.textContent = dict[key];
  });

  // 2. Update tooltip titles
  document.querySelectorAll('[data-i18n-title]').forEach(el => {
    const key = el.getAttribute('data-i18n-title');
    if (dict[key]) el.title = dict[key];
  });

  // 3. Update screen reader aria-labels
  document.querySelectorAll('[data-i18n-aria]').forEach(el => {
    const key = el.getAttribute('data-i18n-aria');
    if (dict[key]) el.setAttribute('aria-label', dict[key]);
  });
  
  // 4. NEW: Visually update the buttons in the Language Modal
  document.querySelectorAll('.lang-btn').forEach(btn => {
    if (btn.getAttribute('data-lang') === lang) {
      btn.classList.remove('secondary'); // Highlight the active language
    } else {
      btn.classList.add('secondary');    // Dim the inactive languages
    }
  });

  // 5. NEW: Sync the dropdown in the Settings Modal
  const langSelect = document.getElementById('languageSelect');
  if (langSelect) {
    langSelect.value = lang;
  }
  
  // Update HTML lang attribute
  document.documentElement.lang = lang;
}
applyLanguage(currentLang);

function setupModal(openBtn, modalEl, closeBtnId) {
  if (!openBtn || !modalEl) return;
  const closeBtn = document.getElementById(closeBtnId);
  openBtn.addEventListener("click", () => modalEl.classList.remove("hidden"));
  if (closeBtn) closeBtn.addEventListener("click", () => modalEl.classList.add("hidden"));
  modalEl.addEventListener("click", (e) => {
    if (e.target === modalEl) modalEl.classList.add("hidden");
  });
}

setupModal(donateBtn, donateModal, "closeDonateModal");
setupModal(discordBtn, discordModal, "closeDiscordModal");
setupModal(languageBtn, languageModal, "closeLanguageModal");
setupModal(shareBtn, shareModal, "closeShareModal");
if (shareBtn && shareUrlInput) {
    shareBtn.addEventListener("click", () => {
        shareUrlInput.value = window.location.href; // Grabs the exact current page URL
        if (copyFeedback) copyFeedback.style.opacity = '0'; // Reset the "copied" text
    });
}

// 2. Write to clipboard and show feedback when copied
if (copyLinkBtn && shareUrlInput) {
    copyLinkBtn.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(shareUrlInput.value);
            
            // Show "Copied!" feedback
            if (copyFeedback) {
                copyFeedback.style.opacity = '1';
                setTimeout(() => {
                    copyFeedback.style.opacity = '0';
                }, 2500); // Fade out after 2.5 seconds
            }
        } catch (err) {
            console.error("Failed to copy link:", err);
        }
    });
}

const idSearchForm = document.getElementById("idSearchForm");
const idSearchInput = document.getElementById("idSearchInput");

if (idSearchForm && idSearchInput) {
  idSearchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const id = idSearchInput.value.trim();
    if (id) {
      window.location.search = `?id=${encodeURIComponent(id)}`;
    }
  });
}


if (themeToggleBtn) {
  themeToggleBtn.addEventListener("click", () => {
    const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';
    const nextTheme = currentTheme === 'dark' ? 'light' : 'dark';
    Utils.applyTheme(nextTheme, true);
    
    // NOTE: We do not need to redraw the SVGs here. 
    // renderers.js assigns CSS classes (e.g., .cp-m, .cp-v), so styles.css handles the light/dark flip natively!
  });
}


const exportFoldBtn = document.getElementById("exportFoldBtn");
const exportDebugBtn = document.getElementById("exportDebugBtn");

if (exportFoldBtn) {
  exportFoldBtn.addEventListener("click", () => {Utils.exportFold(window.currentResult.cp);});
}

if (exportDebugBtn) {
  exportDebugBtn.addEventListener("click", () => {
      Utils.exportJson(window.currentResult);
  });
}
// --- Coordinate Math ---
function getCPCoords(event, svgEl) {
    const rect = svgEl.getBoundingClientRect();
    // Normalize click to 0.0 -> 1.0 based on CSS rendered size
    const normX = (event.clientX - rect.left) / rect.width;
    const normY = (event.clientY - rect.top) / rect.height;
    
    // Origami unit square is (0,0) at bottom-left. Screen is top-left.
    return {
        x: normX,
        y: 1.0 - normY
    };
}
// --- Coordinate Math & Ray Casting ---
function getSafeBounds(model, compMap = null) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    
    // 1. Prefer compMap if available (These are guaranteed to be pure [x, y] floats from Python)
    if (compMap && compMap.length > 0) {
        for (const facet of compMap) {
            for (const pt of facet.vertices) {
                if (pt[0] < minX) minX = pt[0];
                if (pt[0] > maxX) maxX = pt[0];
                if (pt[1] < minY) minY = pt[1];
                if (pt[1] > maxY) maxY = pt[1];
            }
        }
        return { minX, maxX, minY, maxY };
    }

    // 2. Fallback for Graph Nodes
    const pts = model.vertices || (model.nodes ? model.nodes.map(n => n.pos || [n.x, n.y]) : []);
    for (const pt of pts) {
        if (!pt || typeof pt === 'string') continue; // Skip unparsed stringified Python objects
        
        const x = pt[0] !== undefined ? pt[0] : pt.x;
        const y = pt[1] !== undefined ? pt[1] : pt.y;
        
        if (x !== undefined && y !== undefined) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
        }
    }
    return { minX, maxX, minY, maxY };
}

function getSvgCoords(event, svgEl) {
    const pt = svgEl.createSVGPoint();
    pt.x = event.clientX;
    pt.y = event.clientY;
    const svgP = pt.matrixTransform(svgEl.getScreenCTM().inverse());
    return { x: svgP.x, y: svgP.y };
}

function isPointInPolygon(point, vs) {
    let x = point.x, y = point.y;
    let inside = false;
    for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
        let xi = vs[i][0], yi = vs[i][1];
        let xj = vs[j][0], yj = vs[j][1];
        let intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
        if (intersect) inside = !inside;
    }
    return inside;
}
// --- tree Highlighting Logic ---
// --- Interactive Highlighting Logic ---
function highlightComponent(compId, result) {
    // 1. Clear previous highlights
    document.getElementById('packing-highlight-layer')?.remove();
    document.querySelectorAll('#target-tree line.edge').forEach(line => {
        line.style.stroke = '';
        line.style.strokeWidth = '';
    });

    if (compId !== null && compId !== undefined) {
        // 2. Highlight Tree Edge
        const targetLine = document.querySelector(`#target-tree line.edge[data-comp-id="${compId}"]`);
        if (targetLine) {
            targetLine.style.stroke = 'var(--danger, #ff6b8a)';
            targetLine.style.strokeWidth = '12'; // Thick visual highlight
            targetLine.parentNode.appendChild(targetLine); // Bring visual line to front
            
            // Bring hitbox to the front so it doesn't get buried and remains clickable
            const hitbox = document.querySelector(`#target-tree line.edge-hitbox[data-comp-id="${compId}"]`);
            if (hitbox) hitbox.parentNode.appendChild(hitbox);
        }
    }

    // 3. CRITICAL NEW FIX: Bring all tree nodes back to the very front so they sit on top of the edges
    document.querySelectorAll('#target-tree circle').forEach(node => {
        if (node.parentNode) {
            node.parentNode.appendChild(node);
        }
    });

    if (compId === null || compId === undefined) return;

    // 4. Highlight Packing Facets
    const packingSvg = document.querySelector('#target-packing svg');
    if (packingSvg && result && result.comp_map) {
        const vb = packingSvg.getAttribute('viewBox').split(' ').map(Number);
        const w = vb[2] || SVGSIZE;
        const h = vb[3] || SVGSIZE;

        const layer = makeSvg('g', { id: 'packing-highlight-layer' });
        const facets = result.comp_map.filter(f => f.comp_id === compId);
        
        // Pass comp_map to guarantee clean float bounds for perfect scaling
        const bounds = getSafeBounds(result.packing, result.comp_map);
        const scale = fitScale(bounds, w, h);

        facets.forEach(facet => {
            const points = facet.vertices.map(v => {
                const sx = transformX(v[0], bounds, scale, w);
                const sy = transformY(v[1], bounds, scale, h);
                return `${sx},${sy}`;
            }).join(' ');

            layer.appendChild(makeSvg('polygon', {
                points: points,
                fill: 'rgba(255, 107, 138, 0.4)',
                'stroke-width': '0',
                'pointer-events': 'none' // Crucial: prevents overlay from blocking future clicks
            }));
        });
        packingSvg.appendChild(layer);
    }
}
// Reliable bounds calculator for raw float arrays
function getBoundsFromArray(vertices) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const v of vertices) {
        if (!v) continue;
        if (v[0] < minX) minX = v[0];
        if (v[0] > maxX) maxX = v[0];
        if (v[1] < minY) minY = v[1];
        if (v[1] > maxY) maxY = v[1];
    }
    if (minX === Infinity) return { minX: 0, maxX: 1, minY: 0, maxY: 1 };
    return { minX, maxX, minY, maxY };
}

function highlightCpReference(svg, targetXY, ancestryArray, cartesianVertices) {
    // 1. Clear any existing highlight layer
    let layer = svg.querySelector('#cp-highlight-layer');
    if (layer) layer.remove();

    // 2. Create a new layer at the top of the SVG stack
    layer = makeSvg('g', { id: 'cp-highlight-layer' });
    svg.appendChild(layer);

    if (!targetXY) return;

    // 3. Set up identical projection math to align with the visual CP
    const vb = svg.getAttribute('viewBox').split(' ').map(Number);
    const w = vb[2] || SVGSIZE;
    const h = vb[3] || SVGSIZE;
    
    const bounds = getBoundsFromArray(cartesianVertices);
    const scale = fitScale(bounds, w, h);

    const tx = (x) => transformX(x, bounds, scale, w);
    const ty = (y) => transformY(y, bounds, scale, h);

    if (ancestryArray && ancestryArray.length > 0) {
        // SUCCESS: Draw the reference creases
        for (const entry of ancestryArray) {
            if (entry.function_name === 'root') continue;
            
            const nc1 = entry.new_crease_v1;
            const nc2 = entry.new_crease_v2;
            
            if (nc1 && nc2) {
                layer.appendChild(makeSvg('line', {
                    x1: tx(nc1[0]), y1: ty(nc1[1]),
                    x2: tx(nc2[0]), y2: ty(nc2[1]),
                    stroke: 'var(--accent)',
                    'stroke-width': '2',
                    'stroke-linecap': 'round'
                }));
            }
        }

        // Draw Green Dot for the target vertex
        layer.appendChild(makeSvg('circle', {
            cx: tx(targetXY[0]), cy: ty(targetXY[1]),
            r: '5', fill: 'var(--node-fill)', stroke: 'var(--node-stroke)', 'stroke-width': '2'
        }));
    } else {
        // FAILURE: Draw Red Dot
        layer.appendChild(makeSvg('circle', {
            cx: tx(targetXY[0]), cy: ty(targetXY[1]),
            r: '15', fill: 'var(--cp-m', stroke: 'var(--cp-b)', 'stroke-width': '3'
        }));
    }
}

// --- Dynamic SVG Rendering ---
function populatePanel(containerId, renderFn, data, options = {}) {
    if (!data) return null;
    const container = document.getElementById(containerId);
    if (!container) return null;
    container.innerHTML = ''; 
    
    let viewBox = options.viewBox || `0 0 ${SVGSIZE} ${SVGSIZE}`;

    const svg = makeSvg("svg", { 
        viewBox: viewBox, 
        style: "width: 100%; height: 100%; display: block; overflow: visible;" 
    });
    
    if (renderFn === renderHeatSvg) {
        renderFn(svg, data);
    } else if (renderFn === renderGraphSvg) {
        renderFn(svg, data, {width: options.w || SVGSIZE, height: options.h || SVGSIZE });
    } else {
        renderFn(svg, data, options.w || SVGSIZE, options.h || SVGSIZE);
    }
    
    container.appendChild(svg);
    return svg;
}

function drawAllPanels(result) {
    const cpSvg = populatePanel("target-cp", renderCpSvg, result.cp, {w: SVGSIZE, h: SVGSIZE});
    setupInteractiveSvg(cpSvg, "CP", result);
    
    const packingSvg = populatePanel("target-packing", renderPackingSvg, result.packing, {w: SVGSIZE, h: SVGSIZE});
    setupInteractiveSvg(packingSvg, "Packing", result);
    
    const treeSvg = populatePanel("target-tree", renderGraphSvg, result.tree, {w: SVGSIZE, h: SVGSIZE,});
    setupInteractiveSvg(treeSvg, "Tree", result);
    
    populatePanel("target-topology", renderGraphSvg, result.topology, {w: SVGSIZE, h: SVGSIZE,});
    populatePanel("target-tiling", renderGraphSvg, result.solved_tiling, {w: SVGSIZE, h: SVGSIZE,});
    populatePanel("target-fold", renderFoldSvg, result.fold, {w: SVGSIZE, h: SVGSIZE});
    populatePanel("target-heat", renderHeatSvg, result.heat, {w: SVGSIZE, h: SVGSIZE});
}

function setupInteractiveSvg(svg, name, result) { 
    if (!svg) return;
    svg.style.cursor = name === "Tree" ? "pointer" : "crosshair";

    // --- MASSIVE CLICK WINDOW FOR TREE EDGES ---
    if (name === "Tree") {
        // Wait briefly for the DOM to append the SVG children
        setTimeout(() => {
            const edges = svg.querySelectorAll('line.edge');
            edges.forEach(edge => {
                // Prevent infinite duplication on re-renders
                if (edge.nextSibling && edge.nextSibling.classList && edge.nextSibling.classList.contains('edge-hitbox')) return;
                
                const fatBox = edge.cloneNode(true);
                fatBox.setAttribute('stroke', 'transparent');
                fatBox.setAttribute('stroke-width', '25'); // Invisible 25px wide click target
                fatBox.setAttribute('class', 'edge-hitbox');
                fatBox.style.cursor = 'pointer';
                
                // Insert directly above the visual line
                edge.parentNode.insertBefore(fatBox, edge.nextSibling);
            });
        }, 50);
    }

    svg.addEventListener("click", (e) => {
        const pt = getSvgCoords(e, svg);
// ---------------------------------------------------------
        // 1. CP CLICK LOGIC (Find closest vertex in SVG ViewBox Space)
        // ---------------------------------------------------------
        if (name === "CP" && result && result.cp) {
            const pt = getSvgCoords(e, svg);
            const cartesianVertices = (result.cp.vertices || []).map(v => Utils.Vertex4DtoCartesian(v));
            if (cartesianVertices.length === 0) return;

            // Generate scale to map math vertices to pixel hits
            const bounds = getBoundsFromArray(cartesianVertices);
            const vb = svg.getAttribute('viewBox').split(' ').map(Number);
            const w = vb[2] || SVGSIZE;
            const h = vb[3] || SVGSIZE;
            const scale = fitScale(bounds, w, h);
            
            const tx = (x) => transformX(x, bounds, scale, w);
            const ty = (y) => transformY(y, bounds, scale, h);

            let closestIndex = -1;
            let minDistance = Infinity;

            cartesianVertices.forEach((v, index) => {
                const svgX = tx(v[0]);
                const svgY = ty(v[1]);
                const dist = Math.hypot(svgX - pt.x, svgY - pt.y);
                if (dist < minDistance) {
                    minDistance = dist;
                    closestIndex = index;
                }
            });

            // Threshold in SVG pixels (e.g., 30 pixels on a SVGSIZExSVGSIZE canvas)
            const CLICK_THRESHOLD_SVG = 30; 
            const lang = localStorage.getItem('explori_lang') || 'en';
            const dict = Locales[lang] || Locales['en'];
            
            if (minDistance <= CLICK_THRESHOLD_SVG) {
                const targetXY = cartesianVertices[closestIndex];
                const ancestry = result.refs ? result.refs[closestIndex] : null;

                if (ancestry && ancestry.length > 0) {
                    renderReferenceWorkspace(ancestry, targetXY);
                    highlightCpReference(svg, targetXY, ancestry, cartesianVertices);
                } else {
                    const workspace = document.getElementById("refsWorkspace");
                    if (workspace) workspace.innerHTML = `<p>${dict.noRefsFound}</p>`;
                    highlightCpReference(svg, targetXY, null, cartesianVertices);
                }
            } else {
                // 1. Remove the highlight overlay from the CP
                const layer = svg.querySelector('#cp-highlight-layer');
                if (layer) layer.remove();

                // 2. Clear the reference area and show the placeholder text
                const workspace = document.getElementById("refsWorkspace");
                if (workspace) {
                    workspace.style.display = "block"; // Reset from flex layout to block for text
                    workspace.innerHTML = `<p style='color: var(--text-muted, #738090); margin-top: 1rem;'>${dict.clickReference}</p>`;
                }
            }
        }

        if (name === "Packing" && result && result.comp_map) {
            const vb = svg.getAttribute('viewBox').split(' ').map(Number);
            const w = vb[2] || SVGSIZE;
            const h = vb[3] || SVGSIZE;
            
            // Bypass corrupt Vertex4 strings using the clean comp_map floats
            const bounds = getSafeBounds(result.packing, result.comp_map);
            const scale = fitScale(bounds, w, h);
            
            let clickedCompId = null;

            for (const facet of result.comp_map) {
                // Pre-map mathematical vertices to the exact visual SVG coordinates
                const svgPolygon = facet.vertices.map(v => [
                    transformX(v[0], bounds, scale, w),
                    transformY(v[1], bounds, scale, h)
                ]);

                if (isPointInPolygon(pt, svgPolygon)) {
                    clickedCompId = facet.comp_id;
                    break;
                }
            }
            highlightComponent(clickedCompId, result);
        }

        if (name === "Tree" && result) {
            // Trigger on either the visual edge OR the invisible fat hitbox
            const edge = e.target.closest('line.edge, line.edge-hitbox');
            if (edge) {
                const compId = parseInt(edge.getAttribute('data-comp-id'));
                if (!isNaN(compId)) highlightComponent(compId, result);
            } else {
                highlightComponent(null, result);
            }
        }
    });
}
// --- View Logic ---
async function initView() {
    Utils.applyTheme(Utils.readStoredThemePreference() || 'system', false);

    // Fetch dictionary for current language
    const lang = localStorage.getItem('explori_lang') || 'en';
    const dict = Locales[lang] || Locales['en'];

    const urlParams = new URLSearchParams(window.location.search);
    const fullId = urlParams.get('id') || '';
    const titleEl = document.getElementById("viewTitle");
    const mainEl = document.querySelector("main"); // Target the main body area directly

    // Reset title styling and text
    if (titleEl) {
        titleEl.style.color = ''; 
        // Note: loadingPattern should already be in your dict from the previous step
        titleEl.textContent = dict.loadingPattern || "Loading Pattern..."; 
    }

    // Hide all layout panels AND export buttons completely so the page is empty
    const layoutContainers = document.querySelectorAll('.dash-row-2col, .dash-row-3col, .panel, button[id*="download"], button[id*="export"], .export-btn');
    layoutContainers.forEach(c => c.style.display = 'none');

    const loadingImg = document.createElement('img');
    loadingImg.id = 'loadingSpinner';
    loadingImg.src = '/assets/robot_loading.svg';
    loadingImg.style.display = 'block';
    loadingImg.style.margin = '15vh auto'; // Center heavily in the empty main space
    loadingImg.style.width = '600px';
    
    // Inject directly into the main element
    if (mainEl) mainEl.appendChild(loadingImg);

    // const luckyBtn = document.createElement('button');
    // luckyBtn.id = 'luckyBtn';
    // luckyBtn.textContent = dict.viewRandomCp;
    // luckyBtn.style.display = 'block';
    // luckyBtn.style.margin = '2rem auto'; 
    
    // luckyBtn.addEventListener('click', () => {
    //     const randomId = Math.floor(Math.random() * SVGSIZE000) + 1;
    //     window.location.search = `?id=5d${randomId}`;
    // });

    const showError = (msg) => {
        if (titleEl) {
            titleEl.textContent = msg;
            titleEl.style.color = 'var(--danger, #ff6b8a)';
        }
        
        const spinner = document.getElementById('loadingSpinner');
        if (spinner) spinner.remove();

        // Inject the "I'm feeling lucky" button directly into the main element
        // if (!document.getElementById('luckyBtn') && mainEl) {
        //     mainEl.appendChild(luckyBtn);
        // }
    };

    // 1. Strict Parsing: Checks for [1 digit N][n, b, or d][1+ digit ID]
    const match = fullId.match(/^(\d)([nbd])(\d+)$/i);
    if (!match) {
        showError(dict.errInvalidId);
        return;
    }

    const N = parseInt(match[1], 10);
    const symChar = match[2].toLowerCase();
    const tilingId = match[3];

    let sym = 'none';
    if (symChar === 'd') sym = 'diag';
    else if (symChar === 'b') sym = 'book';

    try {
        const response = await fetch(`/api/fetch_tiling?id=${tilingId}&N=${N}&sym=${sym}`);
        if (!response.ok) throw new Error(dict.errNotFound);
        
        const data = await response.json();
        const result = data.results && data.results[0];
        
        if (!result || !result.cp) throw new Error(dict.errCorrupted);

        // Format a nice title
        if (titleEl) {
            const symTitle = sym.charAt(0).toUpperCase() + sym.slice(1);
            titleEl.textContent = `${dict.patternTitlePrefix} ${N}${symChar}${tilingId}`;
        }
        // Remove loading spinner and reveal containers and export buttons
        const spinner = document.getElementById('loadingSpinner');
        if (spinner) spinner.remove();
        layoutContainers.forEach(c => c.style.display = '');

        // Save globally
        window.currentResult = result;
        drawAllPanels(result);

        // --- Smart Initial Load: Find vertex aligned with the most other vertices ---
        const rawVertices = result.cp.vertices || [];
        const cartesianVertices = rawVertices.map(v => Utils.Vertex4DtoCartesian(v));
        const cpSvg = document.querySelector('#target-cp svg');

        let bestIdx = -1;
        let maxAligned = -1;

        // Bulletproof coordinate extractor to handle the 4 fractions (x, y, z, w)
        // gracefully handling both flat arrays [num, den, num, den...] and object properties
        const getCoord = (v, c) => {
            if (Array.isArray(v)) {
                return { n: v[c * 2], d: v[c * 2 + 1] };
            } else {
                const keys = ['x', 'y', 'z', 'w'];
                const val = v[keys[c]];
                if (Array.isArray(val)) return { n: val[0], d: val[1] };
                if (val && val.num !== undefined) return { n: val.num, d: val.den };
                return { n: val || 0, d: 1 };
            }
        };

        if (result.refs) {
            for (let i = 0; i < rawVertices.length; i++) {
                const ancestry = result.refs[i];
                
                // Skip invalid sequences and trivial corners (which have length 1)
                if (!ancestry || ancestry.length <= 1) continue; 

                let alignedCount = 0;
                
                // Compare against all other vertices
                for (let j = 0; j < rawVertices.length; j++) {
                    if (i === j) continue;
                    
                    let matchCount = 0;
                    for (let c = 0; c < 4; c++) {
                        const c1 = getCoord(rawVertices[i], c);
                        const c2 = getCoord(rawVertices[j], c);
                        
                        // Cross-multiply to check equality: n1 * d2 === n2 * d1
                        if (c1.n * c2.d === c2.n * c1.d) {
                            matchCount++;
                        }
                    }
                    
                    // Aligned if they share 3 out of the 4 coordinates
                    if (matchCount >= 3) {
                        alignedCount++;
                    }
                }

                if (alignedCount > maxAligned) {
                    maxAligned = alignedCount;
                    bestIdx = i;
                } else if (alignedCount === maxAligned && maxAligned > -1) {
                    // Tie-breaker: prefer the SHORTER folding sequence
                    if (ancestry.length < result.refs[bestIdx].length) {
                        bestIdx = i;
                    }
                }
            }
        }

        // --- Render the chosen reference ---
        if (bestIdx !== -1) {
            renderReferenceWorkspace(result.refs[bestIdx], cartesianVertices[bestIdx]);
            if (cpSvg) highlightCpReference(cpSvg, cartesianVertices[bestIdx], result.refs[bestIdx], cartesianVertices);
        } else if (cartesianVertices.length > 0) {
            // Fallback: If no complex vertices exist, load the first available
            const fallbackIdx = Object.keys(result.refs || {})[0] || 0;
            const fallbackAncestry = result.refs ? result.refs[fallbackIdx] : [];
            
            renderReferenceWorkspace(fallbackAncestry, cartesianVertices[fallbackIdx]);
            if (cpSvg) highlightCpReference(cpSvg, cartesianVertices[fallbackIdx], fallbackAncestry, cartesianVertices);
        } else {
            const workspace = document.getElementById("refsWorkspace");
            if (workspace) workspace.innerHTML = `<p>${dict.noRefsFound}</p>`;
        }
        
        // mainEl.appendChild(luckyBtn);

    } catch (err) {
        // Strip the native JS "Error: " if the throw already included our translated message
        const rawMsg = err.message.replace(/^Error:\s*/, '');
        showError(`${dict.errorPrefix} ${rawMsg}`);
    }
}

// Start sequence
initView();