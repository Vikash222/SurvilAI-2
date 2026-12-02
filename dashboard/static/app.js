const state = {
    cameras: [],
    people: [],
    events: [],
    selectedCameraId: null,
    activeUploadPersonId: null,
    activeDetailPersonId: null,
    peopleQuery: "",
    eventTypeFilter: "all",
    syncPaused: false,
    syncTimerId: null,
    lastSignatures: {
        cameras: "",
        people: "",
        events: "",
    },
    previewObjectUrls: [],
};

// ==============================
// API HELPERS
// ==============================

async function apiGet(path) {
    const response = await fetch(path);
    if (!response.ok) {
        throw new Error(await response.text());
    }
    return response.json();
}

async function apiJson(path, method, body) {
    const response = await fetch(path, {
        method,
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(data.error || "Request failed");
    }
    return data;
}

// ==============================
// UTILITIES & FEEDBACK
// ==============================

function esc(value) {
    return String(value ?? "").replace(
        /[&<>"']/g,
        (ch) =>
            ({
                "&": "&amp;",
                "<": "&lt;",
                ">": "&gt;",
                '"': "&quot;",
                "'": "&#39;",
            }[ch])
    );
}

function formatTimestamp(raw) {
    if (!raw) return "—";
    const parsed = new Date(raw);
    if (Number.isNaN(parsed.getTime())) return String(raw);
    return parsed.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
    });
}

function parseEventMetadata(raw) {
    if (!raw) return null;
    try {
        return JSON.parse(raw);
    } catch {
        return null;
    }
}

function notify(message, tone = "info") {
    const region = document.getElementById("status-toast");
    if (!region) return;

    const item = document.createElement("div");
    item.className = "toast-item";
    item.dataset.tone = tone;
    item.textContent = message;
    region.appendChild(item);

    window.setTimeout(() => {
        item.remove();
    }, 4000);
}

function setFormError(errorEl, message) {
    if (!errorEl) return;
    if (message) {
        errorEl.textContent = message;
        errorEl.hidden = false;
    } else {
        errorEl.textContent = "";
        errorEl.hidden = true;
    }
}

// ==============================
// NATIVE DIALOGS & CONFIRMATION
// ==============================

function openDialog(id) {
    const dialog = document.getElementById(id);
    if (dialog && !dialog.open) {
        dialog.showModal();
    }
}

function closeDialog(id) {
    const dialog = document.getElementById(id);
    if (dialog && dialog.open) {
        dialog.close();
    }
}

function installLightDismissFallback() {
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (event, dialog) => {
        const rect = dialog.getBoundingClientRect();
        return (
            event.clientX < rect.left ||
            event.clientX > rect.right ||
            event.clientY < rect.top ||
            event.clientY > rect.bottom
        );
    };

    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (event) => {
            pressedOutside = isOutside(event, dialog);
        });
        dialog.addEventListener("pointerup", (event) => {
            if (pressedOutside && isOutside(event, dialog)) {
                dialog.close();
            }
            pressedOutside = false;
        });
    }
}

function confirmAction({ title, message, confirmLabel = "Confirm" }) {
    const dialog = document.getElementById("confirm-modal");
    const titleEl = document.getElementById("confirm-modal-title");
    const msgEl = document.getElementById("confirm-modal-message");
    const acceptBtn = document.getElementById("confirm-modal-accept");

    titleEl.textContent = title;
    msgEl.textContent = message;
    acceptBtn.textContent = confirmLabel;
    dialog.returnValue = "";

    return new Promise((resolve) => {
        const onClose = () => {
            const confirmed = dialog.returnValue === "confirm";
            dialog.returnValue = "";
            resolve(confirmed);
        };
        dialog.addEventListener("close", onClose, { once: true });
        dialog.showModal();
    });
}

// ==============================
// LIVE SVG VISUALIZATIONS
// ==============================

function renderCameraViz(cameras) {
    const svg = document.getElementById("viz-camera-bars");
    const badge = document.getElementById("viz-workers-badge");
    const summary = document.getElementById("camera-online-summary");
    if (!svg) return;

    const liveCams = cameras.filter((c) => c.enabled && (!c.worker || c.worker.connected));
    const totalFps = cameras.reduce((acc, c) => acc + (c.worker ? Number(c.worker.fps || 0) : 0), 0);
    const totalTracks = cameras.reduce(
        (acc, c) => acc + (c.worker ? Number(c.worker.active_tracks || 0) : 0),
        0
    );

    badge.textContent = `${liveCams.length} / ${cameras.length} live`;
    summary.textContent = `${liveCams.length} online · ${totalFps.toFixed(1)} fps · ${totalTracks} tracks`;

    const desc = `<desc>Bar chart of per-camera worker frame rates</desc>`;
    if (!cameras.length) {
        svg.innerHTML = `${desc}<text x="120" y="34" text-anchor="middle" class="viz-label">No camera workers configured</text>`;
        return;
    }

    const visible = cameras.slice(0, 6);
    const maxFps = Math.max(15, ...visible.map((c) => (c.worker ? Number(c.worker.fps || 0) : 0)));
    const slotW = 224 / visible.length;
    const barW = Math.min(24, slotW * 0.56);

    const bars = visible
        .map((cam, idx) => {
            const fps = cam.worker ? Number(cam.worker.fps || 0) : 0;
            const connected = Boolean(cam.enabled && (!cam.worker || cam.worker.connected));
            const ratio = connected ? Math.max(0.14, Math.min(1, fps / maxFps)) : 0.12;
            const barH = Math.round(ratio * 36);
            const x = 8 + idx * slotW + (slotW - barW) / 2;
            const y = 46 - barH;
            const fill = !cam.enabled
                ? "var(--text-subtle)"
                : connected
                  ? "var(--success)"
                  : "var(--danger)";
            const label = `C${cam.id}`;

            return `
                <rect x="${x.toFixed(1)}" y="10" width="${barW.toFixed(1)}" height="36" rx="2" class="viz-track-bg" />
                <rect x="${x.toFixed(1)}" y="${y}" width="${barW.toFixed(1)}" height="${barH}" rx="2" fill="${fill}" />
                <text x="${(x + barW / 2).toFixed(1)}" y="57" text-anchor="middle" class="viz-label">${esc(label)}</text>
            `;
        })
        .join("");

    svg.innerHTML = `${desc}${bars}`;
}

function renderGalleryViz(people) {
    const svg = document.getElementById("viz-gallery-bar");
    const summary = document.getElementById("viz-gallery-summary");
    if (!svg) return;

    let ready = 0;
    let low = 0;
    let empty = 0;

    for (const p of people) {
        const cnt = Number(p.image_count || 0);
        if (cnt >= 3) ready += 1;
        else if (cnt > 0) low += 1;
        else empty += 1;
    }

    summary.textContent = `${ready} ready · ${low} low · ${empty} empty`;
    const desc = `<desc>Segmented distribution of enrolled face image depth per identity</desc>`;
    const total = people.length;

    if (!total) {
        svg.innerHTML = `${desc}
            <rect x="10" y="22" width="220" height="16" rx="3" class="viz-track-bg" />
            <text x="120" y="51" text-anchor="middle" class="viz-label">No identities enrolled</text>
        `;
        return;
    }

    const segments = [
        { count: ready, color: "var(--success)", label: "Ready" },
        { count: low, color: "var(--amber)", label: "Low" },
        { count: empty, color: "var(--danger)", label: "Empty" },
    ];

    let cursor = 10;
    const widthTotal = 220;
    const rects = segments
        .filter((s) => s.count > 0)
        .map((seg) => {
            const w = (seg.count / total) * widthTotal;
            const out = `<rect x="${cursor.toFixed(1)}" y="18" width="${w.toFixed(1)}" height="18" fill="${seg.color}" />`;
            cursor += w;
            return out;
        })
        .join("");

    const pctReady = Math.round((ready / total) * 100);
    svg.innerHTML = `${desc}
        <clipPath id="gal-clip"><rect x="10" y="18" width="220" height="18" rx="3" /></clipPath>
        <rect x="10" y="18" width="220" height="18" rx="3" class="viz-track-bg" />
        <g clip-path="url(#gal-clip)">${rects}</g>
        <text x="10" y="52" class="viz-label">${pctReady}% gallery ready</text>
        <text x="230" y="52" text-anchor="end" class="viz-label">${total} total</text>
    `;
}

function renderTimelineViz(events) {
    const svg = document.getElementById("viz-activity-timeline");
    const summary = document.getElementById("viz-events-summary");
    if (!svg) return;

    const knownCount = events.filter((e) => e.event_type === "known_person").length;
    const unknownCount = events.filter((e) => e.event_type === "unknown_person").length;
    summary.textContent = `${knownCount} known · ${unknownCount} unknown`;

    const desc = `<desc>Stacked bar timeline of known and unknown detection events</desc>`;
    if (!events.length) {
        svg.innerHTML = `${desc}<text x="120" y="34" text-anchor="middle" class="viz-label">No recorded events yet</text>`;
        return;
    }

    // Group events chronologically (oldest -> newest) into 12 buckets
    const ordered = [...events].reverse();
    const bucketCount = 12;
    const buckets = Array.from({ length: bucketCount }, () => ({ known: 0, unknown: 0, other: 0 }));

    ordered.forEach((ev, idx) => {
        const b = Math.min(bucketCount - 1, Math.floor((idx * bucketCount) / ordered.length));
        if (ev.event_type === "known_person") buckets[b].known += 1;
        else if (ev.event_type === "unknown_person") buckets[b].unknown += 1;
        else buckets[b].other += 1;
    });

    const maxTotal = Math.max(1, ...buckets.map((b) => b.known + b.unknown + b.other));
    const slotW = 220 / bucketCount;
    const barW = slotW * 0.68;

    const bars = buckets
        .map((b, idx) => {
            const x = 10 + idx * slotW + (slotW - barW) / 2;
            const hKnown = (b.known / maxTotal) * 38;
            const hOther = (b.other / maxTotal) * 38;
            const hUnknown = (b.unknown / maxTotal) * 38;

            let y = 46;
            let parts = `<rect x="${x.toFixed(1)}" y="8" width="${barW.toFixed(1)}" height="38" rx="1.5" class="viz-track-bg" />`;
            if (hKnown > 0) {
                y -= hKnown;
                parts += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${hKnown.toFixed(1)}" fill="var(--success)" />`;
            }
            if (hOther > 0) {
                y -= hOther;
                parts += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${hOther.toFixed(1)}" fill="var(--amber)" />`;
            }
            if (hUnknown > 0) {
                y -= hUnknown;
                parts += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${hUnknown.toFixed(1)}" fill="var(--danger)" />`;
            }
            return parts;
        })
        .join("");

    svg.innerHTML = `${desc}${bars}
        <text x="10" y="57" class="viz-label">Earlier</text>
        <text x="230" y="57" text-anchor="end" class="viz-label">Latest</text>
    `;
}

function renderConfidenceViz(events) {
    const ringSvg = document.getElementById("viz-recognition-ring");
    const histSvg = document.getElementById("viz-confidence-bars");
    const avgBadge = document.getElementById("viz-avg-conf-badge");
    if (!ringSvg || !histSvg) return;

    const scored = events
        .map((e) => (e.confidence == null ? null : Number(e.confidence)))
        .filter((v) => v !== null && !Number.isNaN(v));

    const avgPct = scored.length
        ? (scored.reduce((a, b) => a + b, 0) / scored.length) * 100
        : null;
    avgBadge.textContent = avgPct === null ? "—" : `${avgPct.toFixed(1)}% avg`;

    // Donut Ring: Known vs Unknown vs Other
    const ringDesc = `<desc>Donut chart showing ratio of known versus unknown recognition events</desc>`;
    const radius = 30;
    const circ = 2 * Math.PI * radius;
    const total = events.length;

    if (!total) {
        ringSvg.innerHTML = `${ringDesc}
            <circle cx="42" cy="42" r="${radius}" fill="none" stroke="var(--surface-3)" stroke-width="8" />
            <text x="42" y="46" text-anchor="middle" class="viz-value-strong">—</text>
        `;
    } else {
        const known = events.filter((e) => e.event_type === "known_person").length;
        const unknown = events.filter((e) => e.event_type === "unknown_person").length;
        const other = Math.max(0, total - known - unknown);

        const segs = [
            { count: known, color: "var(--success)" },
            { count: other, color: "var(--amber)" },
            { count: unknown, color: "var(--danger)" },
        ];

        let offset = 0;
        const arcs = segs
            .filter((s) => s.count > 0)
            .map((s) => {
                const len = (s.count / total) * circ;
                const arc = `<circle cx="42" cy="42" r="${radius}" fill="none" stroke="${s.color}" stroke-width="8" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 42 42)" />`;
                offset += len;
                return arc;
            })
            .join("");

        const centerText = avgPct === null ? `${total}` : `${Math.round(avgPct)}%`;
        ringSvg.innerHTML = `${ringDesc}
            <circle cx="42" cy="42" r="${radius}" fill="none" stroke="var(--surface-3)" stroke-width="8" />
            ${arcs}
            <text x="42" y="46" text-anchor="middle" class="viz-value-strong">${centerText}</text>
        `;
    }

    // 5-bin Confidence Histogram
    const histDesc = `<desc>Histogram of recognition confidence buckets</desc>`;
    const bins = [0, 0, 0, 0, 0];
    for (const val of scored) {
        const idx = Math.min(4, Math.max(0, Math.floor(val * 5)));
        bins[idx] += 1;
    }

    const maxBin = Math.max(1, ...bins);
    const binLabels = ["<20", "20+", "40+", "60+", "80+"];
    const slotW = 136 / 5;
    const barW = slotW * 0.64;

    const bars = bins
        .map((cnt, idx) => {
            const x = 6 + idx * slotW + (slotW - barW) / 2;
            const h = cnt > 0 ? Math.max(3, (cnt / maxBin) * 38) : 0;
            const y = 46 - h;
            const fill = idx >= 3 ? "var(--success)" : idx >= 2 ? "var(--amber)" : "var(--danger)";
            return `
                <rect x="${x.toFixed(1)}" y="8" width="${barW.toFixed(1)}" height="38" rx="1.5" class="viz-track-bg" />
                ${h > 0 ? `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${fill}" />` : ""}
                <text x="${(x + barW / 2).toFixed(1)}" y="57" text-anchor="middle" class="viz-label">${binLabels[idx]}</text>
            `;
        })
        .join("");

    histSvg.innerHTML = `${histDesc}${bars}`;
}

// ==============================
// CAMERA SELECTION & RENDERING
// ==============================

function selectCamera(id) {
    const camera = state.cameras.find((c) => Number(c.id) === Number(id));
    if (!camera) return;

    state.selectedCameraId = Number(camera.id);

    document.querySelectorAll(".camera-row-wrapper").forEach((wrapper) => {
        const isSelected = Number(wrapper.dataset.cameraId) === state.selectedCameraId;
        wrapper.classList.toggle("selected", isSelected);
        const btn = wrapper.querySelector(".camera-row");
        if (btn) {
            if (isSelected) btn.setAttribute("aria-current", "true");
            else btn.removeAttribute("aria-current");
        }
    });

    const stream = document.getElementById("selected-camera-stream");
    const placeholder = document.getElementById("preview-placeholder");
    const liveBadge = document.getElementById("preview-live-badge");
    const hudMetrics = document.getElementById("preview-hud-metrics");
    const fullscreenBtn = document.getElementById("fullscreen-btn");
    const removeBtn = document.getElementById("selected-remove-btn");
    const statusDot = document.getElementById("selected-status-dot");

    const worker = camera.worker;
    let statusLabel = camera.enabled ? "Online / Monitoring" : "Disabled";
    if (camera.enabled && worker) {
        if (worker.connected) {
            statusLabel = `Online · ${worker.fps} fps · ${worker.active_tracks} track(s)`;
        } else if (worker.last_error) {
            statusLabel = `Reconnecting (${worker.last_error})`;
        } else if (worker.running) {
            statusLabel = "Connecting to camera...";
        }
    }

    document.getElementById("selected-camera-name").textContent = camera.name;
    document.getElementById("selected-camera-status").textContent = statusLabel;
    document.getElementById("preview-camera-id").textContent = `CAM-${String(camera.id).padStart(2, "0")}`;
    document.getElementById("preview-camera-source").textContent = camera.source;

    const isConnected = Boolean(camera.enabled && (!worker || worker.connected));
    statusDot.classList.toggle("offline", !isConnected);

    const placeholderTitle = placeholder.querySelector("strong");
    const placeholderText = placeholder.querySelector("span");

    if (isConnected) {
        const currentFeedCam = stream.dataset.cameraId;
        if (currentFeedCam !== String(camera.id) || !stream.getAttribute("src")) {
            stream.dataset.cameraId = String(camera.id);
            stream.setAttribute("src", `/video_feed/${camera.id}?t=${Date.now()}`);
        }
        stream.hidden = false;
        placeholder.hidden = true;
        liveBadge.hidden = false;
        if (worker) {
            hudMetrics.textContent = `${worker.fps} fps · ${worker.active_tracks} tracks`;
            hudMetrics.hidden = false;
        } else {
            hudMetrics.hidden = true;
        }
        fullscreenBtn.disabled = false;
        removeBtn.disabled = false;
    } else {
        stream.removeAttribute("src");
        delete stream.dataset.cameraId;
        stream.hidden = true;
        placeholder.hidden = false;
        liveBadge.hidden = true;
        hudMetrics.hidden = true;
        fullscreenBtn.disabled = true;
        removeBtn.disabled = false;

        if (!camera.enabled) {
            if (placeholderTitle) placeholderTitle.textContent = "Camera disabled";
            if (placeholderText) placeholderText.textContent = "This camera is disabled in the database.";
        } else if (worker && worker.last_error) {
            if (placeholderTitle) placeholderTitle.textContent = "Stream unavailable";
            if (placeholderText) placeholderText.textContent = worker.last_error;
        } else {
            if (placeholderTitle) placeholderTitle.textContent = "Connecting to camera";
            if (placeholderText) placeholderText.textContent = "Waiting for initial decoded video frame...";
        }
    }
}

function clearSelectedCamera() {
    const stream = document.getElementById("selected-camera-stream");
    const placeholder = document.getElementById("preview-placeholder");
    stream.removeAttribute("src");
    delete stream.dataset.cameraId;
    stream.hidden = true;

    const placeholderTitle = placeholder.querySelector("strong");
    const placeholderText = placeholder.querySelector("span");
    if (placeholderTitle) placeholderTitle.textContent = "No active viewport";
    if (placeholderText) placeholderText.textContent = "Select or add a camera to view annotated live detections.";

    placeholder.hidden = false;
    document.getElementById("preview-live-badge").hidden = true;
    document.getElementById("preview-hud-metrics").hidden = true;
    document.getElementById("selected-camera-name").textContent = "Select a camera";
    document.getElementById("selected-camera-status").textContent = "No camera selected";
    document.getElementById("selected-status-dot").classList.add("offline");
    document.getElementById("preview-camera-id").textContent = "—";
    document.getElementById("preview-camera-source").textContent = "—";
    document.getElementById("fullscreen-btn").disabled = true;
    document.getElementById("selected-remove-btn").disabled = true;
}

function renderCameras(cameras) {
    state.cameras = cameras;
    const onlineCount = cameras.filter((cam) => cam.enabled && (!cam.worker || cam.worker.connected)).length;

    document.getElementById("camera-count").textContent = cameras.length;
    document.getElementById("camera-online-count").textContent = `${onlineCount} online`;
    document.getElementById("camera-total-label").textContent = `${cameras.length} configured`;

    renderCameraViz(cameras);

    const signature = JSON.stringify(
        cameras.map((c) => ({
            id: c.id,
            name: c.name,
            source: c.source,
            enabled: c.enabled,
            connected: c.worker ? Boolean(c.worker.connected) : null,
            running: c.worker ? Boolean(c.worker.running) : null,
        }))
    );

    if (signature === state.lastSignatures.cameras) {
        if (state.selectedCameraId !== null) {
            const activeCam = cameras.find((c) => Number(c.id) === Number(state.selectedCameraId));
            if (activeCam && activeCam.worker) {
                const statusEl = document.getElementById("selected-camera-status");
                const hudEl = document.getElementById("preview-hud-metrics");
                if (activeCam.worker.connected) {
                    statusEl.textContent = `Online · ${activeCam.worker.fps} fps · ${activeCam.worker.active_tracks} track(s)`;
                    hudEl.textContent = `${activeCam.worker.fps} fps · ${activeCam.worker.active_tracks} tracks`;
                    hudEl.hidden = false;
                }
            }
        }
        return;
    }
    state.lastSignatures.cameras = signature;

    const list = document.getElementById("cameras");
    if (!cameras.length) {
        list.innerHTML = `<li class="empty">No cameras configured.</li>`;
        state.selectedCameraId = null;
        clearSelectedCamera();
        return;
    }

    list.innerHTML = cameras
        .map((camera) => {
            const isSelected = Number(camera.id) === Number(state.selectedCameraId);
            const code = `CAM-${String(camera.id).padStart(2, "0")}`;
            const worker = camera.worker;
            const isConnected = Boolean(camera.enabled && (!worker || worker.connected));
            const statusClass = !camera.enabled ? "offline" : isConnected ? "live" : "offline";
            const statusText = !camera.enabled
                ? "OFFLINE"
                : isConnected
                  ? "LIVE"
                  : worker && worker.running
                    ? "RETRY"
                    : "OFFLINE";

            return `
                <li class="camera-row-wrapper ${isSelected ? "selected" : ""}" data-camera-id="${camera.id}">
                    <button
                        type="button"
                        class="camera-row"
                        data-action="select-camera"
                        data-camera-id="${camera.id}"
                        ${isSelected ? 'aria-current="true"' : ""}
                    >
                        <div class="camera-row-info">
                            <strong>${esc(camera.name)}</strong>
                            <span class="camera-row-meta">${code} · ${esc(camera.source)}</span>
                        </div>
                        <span class="camera-row-status ${statusClass}">
                            <span class="status-dot ${isConnected ? "" : "offline"}" aria-hidden="true"></span>
                            ${statusText}
                        </span>
                    </button>
                    <button
                        type="button"
                        class="camera-remove-btn"
                        data-action="remove-camera"
                        data-camera-id="${camera.id}"
                        aria-label="Remove ${esc(camera.name)}"
                    >×</button>
                </li>
            `;
        })
        .join("");

    const stillExists = cameras.some((c) => Number(c.id) === Number(state.selectedCameraId));
    if (state.selectedCameraId === null || !stillExists) {
        selectCamera(cameras[0].id);
    } else {
        selectCamera(state.selectedCameraId);
    }
}

async function removeCamera(id) {
    const camera = state.cameras.find((c) => Number(c.id) === Number(id));
    const name = camera ? camera.name : `CAM-${id}`;

    const confirmed = await confirmAction({
        title: "Remove Camera",
        message: `Remove "${name}" from SurvilAI? Active monitoring for this source will stop.`,
        confirmLabel: "Remove Camera",
    });
    if (!confirmed) return;

    try {
        await apiJson(`/api/cameras/${id}`, "DELETE");
        if (Number(state.selectedCameraId) === Number(id)) {
            state.selectedCameraId = null;
            clearSelectedCamera();
        }
        state.lastSignatures.cameras = "";
        notify(`Removed camera "${name}".`, "success");
        await load();
    } catch (error) {
        notify(error.message, "error");
    }
}

// ==============================
// PEOPLE & GALLERY RENDERING
// ==============================

function renderPeople(people) {
    state.people = people;
    const totalImages = people.reduce((acc, p) => acc + Number(p.image_count || 0), 0);

    document.getElementById("people-count").textContent = people.length;
    document.getElementById("people-images-summary").textContent = `${totalImages} images`;

    renderGalleryViz(people);

    const query = state.peopleQuery.trim().toLowerCase();
    const filtered = query
        ? people.filter(
              (p) =>
                  String(p.name || "").toLowerCase().includes(query) ||
                  String(p.external_ref || "").toLowerCase().includes(query)
          )
        : people;

    const signature = JSON.stringify(filtered) + `::${query}`;
    if (signature === state.lastSignatures.people) {
        return;
    }
    state.lastSignatures.people = signature;

    const tbody = document.getElementById("people");
    if (!filtered.length) {
        tbody.innerHTML = `
            <tr>
                <td colspan="5" class="empty">
                    ${people.length ? "No matching identities." : "No identities enrolled."}
                </td>
            </tr>
        `;
        return;
    }

    tbody.innerHTML = filtered
        .map((person) => {
            const imageCount = Number(person.image_count || 0);
            const active = Boolean(person.active);
            const initial = (person.name || "?").trim().charAt(0).toUpperCase() || "?";
            const imgBadgeCls = imageCount >= 3 ? "badge-success" : imageCount > 0 ? "badge-amber" : "badge-danger";

            return `
                <tr>
                    <td data-label="Name">
                        <div class="person-table-name">
                            <span class="person-avatar" aria-hidden="true">${esc(initial)}</span>
                            <strong>${esc(person.name)}</strong>
                        </div>
                    </td>
                    <td data-label="Roll / Ref" class="mono">${esc(person.external_ref || "—")}</td>
                    <td data-label="Images">
                        <span class="badge ${imgBadgeCls}">${imageCount}</span>
                    </td>
                    <td data-label="Status">
                        <span class="badge ${active ? "badge-success" : "badge-danger"}">
                            ${active ? "● Active" : "○ Inactive"}
                        </span>
                    </td>
                    <td data-label="Actions">
                        <div class="person-actions">
                            <button
                                type="button"
                                class="btn btn-secondary btn-compact"
                                data-action="view-person"
                                data-person-id="${person.id}"
                            >Manage</button>
                            <button
                                type="button"
                                class="btn btn-primary btn-compact"
                                data-action="upload-person"
                                data-person-id="${person.id}"
                            >Upload</button>
                            <button
                                type="button"
                                class="btn btn-danger btn-compact"
                                data-action="delete-person"
                                data-person-id="${person.id}"
                            >Delete</button>
                        </div>
                    </td>
                </tr>
            `;
        })
        .join("");
}

async function openPersonDetail(personId) {
    state.activeDetailPersonId = Number(personId);
    const metaContainer = document.getElementById("person-detail-meta");
    const gallery = document.getElementById("person-detail-images");
    const titleEl = document.getElementById("person-detail-title");

    metaContainer.innerHTML = "";
    gallery.innerHTML = `<p class="empty">Loading enrolled faces...</p>`;
    openDialog("person-detail-modal");

    try {
        const [person, images] = await Promise.all([
            apiGet(`/api/people/${personId}`),
            apiGet(`/api/people/${personId}/images`),
        ]);

        titleEl.textContent = person.name;
        metaContainer.innerHTML = `
            <div class="detail-meta-card">
                <span>NAME</span>
                <strong>${esc(person.name)}</strong>
            </div>
            <div class="detail-meta-card">
                <span>ROLL / REF</span>
                <strong class="mono">${esc(person.external_ref || "—")}</strong>
            </div>
            <div class="detail-meta-card">
                <span>IMAGES</span>
                <strong class="mono">${Number(person.image_count || 0)}</strong>
            </div>
            <div class="detail-meta-card">
                <span>STATUS</span>
                <strong>${person.active ? "Active" : "Inactive"}</strong>
            </div>
        `;

        if (!images.length) {
            gallery.innerHTML = `<p class="empty">No face images enrolled yet.</p>`;
            return;
        }

        gallery.innerHTML = images
            .map(
                (img) => `
                    <div class="enrolled-card">
                        <img
                            src="/person-images/${encodeURIComponent(img.image_path)}"
                            alt="Enrolled face image for ${esc(person.name)}"
                            loading="lazy"
                        >
                        <div class="enrolled-card-footer">
                            <span>#${img.id}</span>
                            <button
                                type="button"
                                class="btn btn-danger btn-compact"
                                data-action="delete-face-image"
                                data-image-id="${img.id}"
                                aria-label="Delete enrolled image ${img.id}"
                            >Remove</button>
                        </div>
                    </div>
                `
            )
            .join("");
    } catch (error) {
        gallery.innerHTML = `<p class="empty">${esc(error.message)}</p>`;
    }
}

async function deleteFaceImage(imageId) {
    const confirmed = await confirmAction({
        title: "Remove Face Image",
        message: "Delete this enrolled face image and its embedding from the local gallery?",
        confirmLabel: "Remove Image",
    });
    if (!confirmed) return;

    try {
        await apiJson(`/api/people/images/${imageId}`, "DELETE");
        state.lastSignatures.people = "";
        notify("Enrolled image removed.", "success");
        await load();
        if (state.activeDetailPersonId) {
            await openPersonDetail(state.activeDetailPersonId);
        }
    } catch (error) {
        notify(error.message, "error");
    }
}

function clearUploadPreview() {
    for (const url of state.previewObjectUrls) {
        URL.revokeObjectURL(url);
    }
    state.previewObjectUrls = [];
    const preview = document.getElementById("person-upload-preview");
    if (preview) preview.innerHTML = "";
}

function openUploadDialog(personId) {
    const person = state.people.find((p) => Number(p.id) === Number(personId));
    state.activeUploadPersonId = Number(personId);

    const form = document.getElementById("person-upload-form");
    form.reset();
    clearUploadPreview();

    document.getElementById("person-upload-subtitle").textContent = person
        ? `Enroll face photos for ${person.name} (${person.external_ref || "No ref"}).`
        : "Enroll face photos for this identity.";
    document.getElementById("person-upload-status").textContent = "";

    openDialog("person-upload-modal");
}

async function deletePerson(personId) {
    const person = state.people.find((p) => Number(p.id) === Number(personId));
    const name = person ? person.name : `ID #${personId}`;

    const confirmed = await confirmAction({
        title: "Delete Identity",
        message: `Delete "${name}" and all stored face embeddings for this person?`,
        confirmLabel: "Delete Identity",
    });
    if (!confirmed) return;

    try {
        await apiJson(`/api/people/${personId}`, "DELETE");
        state.lastSignatures.people = "";
        notify(`Deleted "${name}".`, "success");
        await load();
    } catch (error) {
        notify(error.message, "error");
    }
}

// ==============================
// EVENTS RENDERING & SNAPSHOTS
// ==============================

function getEventBadgeMeta(eventType) {
    if (eventType === "known_person") {
        return { cls: "badge-success", symbol: "●" };
    }
    if (eventType === "unknown_person") {
        return { cls: "badge-danger", symbol: "▲" };
    }
    return { cls: "badge-amber", symbol: "◆" };
}

function renderEvents(events) {
    state.events = events;
    document.getElementById("event-count").textContent = events.length;

    renderTimelineViz(events);
    renderConfidenceViz(events);

    const filter = state.eventTypeFilter;
    const filtered =
        filter === "all" ? events : events.filter((ev) => ev.event_type === filter);

    const cameraNames = new Map(state.cameras.map((c) => [Number(c.id), c.name]));
    const personNames = new Map(state.people.map((p) => [Number(p.id), p.name]));

    const signature =
        JSON.stringify(filtered) +
        `::${filter}::${state.cameras.length}::${state.people.length}`;
    if (signature === state.lastSignatures.events) {
        return;
    }
    state.lastSignatures.events = signature;

    const tbody = document.getElementById("events");
    if (!filtered.length) {
        tbody.innerHTML = `
            <tr>
                <td colspan="7" class="empty">
                    ${events.length ? "No events match this filter." : "No events recorded."}
                </td>
            </tr>
        `;
        return;
    }

    tbody.innerHTML = filtered
        .map((event) => {
            const camName = event.camera_id
                ? cameraNames.get(Number(event.camera_id)) || `CAM-${event.camera_id}`
                : "—";
            const personName = event.person_id
                ? personNames.get(Number(event.person_id)) || `Person #${event.person_id}`
                : "Unknown";
            const badge = getEventBadgeMeta(event.event_type);

            const meta = parseEventMetadata(event.metadata_json);
            const quorumText =
                meta && meta.votes != null && meta.window != null
                    ? `${meta.votes}/${meta.window}`
                    : event.track_id || "—";

            const hasConfidence = event.confidence !== null && event.confidence !== undefined;
            const pct = hasConfidence ? Math.max(0, Math.min(100, Number(event.confidence) * 100)) : 0;
            const confidenceMarkup = hasConfidence
                ? `
                    <div class="confidence-cell">
                        <span class="mono">${pct.toFixed(1)}%</span>
                        <span class="confidence-meter" aria-hidden="true">
                            <span class="confidence-meter-fill" style="width: ${pct.toFixed(1)}%"></span>
                        </span>
                    </div>
                `
                : `<span class="mono">—</span>`;

            const snapshotMarkup = event.snapshot_path
                ? `<button type="button" class="btn btn-secondary btn-compact" data-action="open-snapshot" data-event-id="${event.id}">Inspect</button>`
                : `<span class="field-hint">None</span>`;

            return `
                <tr>
                    <td data-label="Time" class="mono" title="${esc(event.occurred_at)}">${esc(formatTimestamp(event.occurred_at))}</td>
                    <td data-label="Event">
                        <span class="badge ${badge.cls}">${badge.symbol} ${esc(event.event_type)}</span>
                    </td>
                    <td data-label="Camera">${esc(camName)}</td>
                    <td data-label="Identity">${esc(personName)}</td>
                    <td data-label="Quorum" class="mono">${esc(quorumText)}</td>
                    <td data-label="Score">${confidenceMarkup}</td>
                    <td data-label="Snapshot">${snapshotMarkup}</td>
                </tr>
            `;
        })
        .join("");
}

function openSnapshot(eventId) {
    const event = state.events.find((e) => Number(e.id) === Number(eventId));
    if (!event || !event.snapshot_path) return;

    const filename = event.snapshot_path.split("/").pop();
    const camera = state.cameras.find((c) => Number(c.id) === Number(event.camera_id));
    const person = state.people.find((p) => Number(p.id) === Number(event.person_id));

    document.getElementById("snapshot-image").src = `/snapshots/${encodeURIComponent(filename)}`;
    document.getElementById("snapshot-info").innerHTML = `
        <div class="detail-meta-card">
            <span>EVENT</span>
            <strong>${esc(event.event_type)}</strong>
        </div>
        <div class="detail-meta-card">
            <span>CAMERA</span>
            <strong>${esc(camera ? camera.name : `CAM-${event.camera_id || "—"}`)}</strong>
        </div>
        <div class="detail-meta-card">
            <span>IDENTITY</span>
            <strong>${esc(person ? person.name : event.person_id ? `Person #${event.person_id}` : "Unknown")}</strong>
        </div>
        <div class="detail-meta-card">
            <span>TIME</span>
            <strong class="mono">${esc(formatTimestamp(event.occurred_at))}</strong>
        </div>
    `;

    openDialog("snapshot-modal");
}

// ==============================
// DATA SYNC LOOP
// ==============================

async function load() {
    const healthEl = document.getElementById("health");
    const pillEl = document.getElementById("health-pill");
    const runtimeEl = document.getElementById("runtime-backend");
    const reembedBtn = document.getElementById("reembed-btn");
    const lastSyncEl = document.getElementById("last-sync-label");

    try {
        const [health, cameras, people, events] = await Promise.all([
            apiGet("/api/health"),
            apiGet("/api/cameras"),
            apiGet("/api/people"),
            apiGet("/api/events"),
        ]);

        const isOk = health.status === "ok";
        pillEl.dataset.state = isOk ? "ok" : "error";
        healthEl.textContent = isOk ? "Local / Online" : "Offline";

        if (runtimeEl) {
            const providers = Array.isArray(health.providers) ? health.providers : [];
            const accel = providers.some((p) => p.includes("CoreML")) ? "CoreML" : "CPU";
            runtimeEl.textContent = `${health.backend || "insightface:buffalo_l"} · ${accel}`;
        }

        if (reembedBtn) {
            reembedBtn.hidden = !(Number(health.legacy_embeddings || 0) > 0);
        }

        if (lastSyncEl) {
            lastSyncEl.textContent = `Synced ${new Date().toLocaleTimeString()}`;
        }

        renderCameras(cameras);
        renderPeople(people);
        renderEvents(events);
    } catch (error) {
        console.error(error);
        pillEl.dataset.state = "error";
        healthEl.textContent = "Dashboard error";
        if (!state.lastSignatures.cameras) {
            document.getElementById("cameras").innerHTML = `<li class="empty">Unable to load cameras.</li>`;
        }
        if (!state.lastSignatures.people) {
            document.getElementById("people").innerHTML = `<tr><td colspan="5" class="empty">Unable to load identities.</td></tr>`;
        }
        if (!state.lastSignatures.events) {
            document.getElementById("events").innerHTML = `<tr><td colspan="7" class="empty">Unable to load events.</td></tr>`;
        }
    }
}

function startSyncLoop() {
    if (state.syncTimerId !== null) {
        window.clearInterval(state.syncTimerId);
    }
    state.syncTimerId = window.setInterval(() => {
        if (!state.syncPaused && !document.hidden) {
            load();
        }
    }, 5000);
}

// ==============================
// EVENT BINDING & BOOT
// ==============================

function init() {
    installLightDismissFallback();

    document.addEventListener("visibilitychange", () => {
        if (!document.hidden && !state.syncPaused) {
            load();
        }
    });

    document.addEventListener("click", (event) => {
        const closeTrigger = event.target.closest("[data-close-dialog]");
        if (closeTrigger) {
            closeDialog(closeTrigger.dataset.closeDialog);
            return;
        }

        const actionEl = event.target.closest("[data-action]");
        if (!actionEl) return;

        const { action, cameraId, personId, imageId, eventId } = actionEl.dataset;
        if (action === "select-camera") selectCamera(cameraId);
        else if (action === "remove-camera") removeCamera(cameraId);
        else if (action === "view-person") openPersonDetail(personId);
        else if (action === "upload-person") openUploadDialog(personId);
        else if (action === "delete-person") deletePerson(personId);
        else if (action === "delete-face-image") deleteFaceImage(imageId);
        else if (action === "open-snapshot") openSnapshot(eventId);
    });

    document.getElementById("reembed-btn").addEventListener("click", async () => {
        const btn = document.getElementById("reembed-btn");
        btn.disabled = true;
        try {
            const res = await apiJson("/api/people/reembed", "POST");
            notify(`Upgraded ${res.upgraded || 0} legacy embedding(s) to 512-D.`, "success");
            state.lastSignatures.people = "";
            await load();
        } catch (error) {
            notify(error.message, "error");
        } finally {
            btn.disabled = false;
        }
    });

    document.getElementById("open-camera-modal-btn").addEventListener("click", () => {
        const form = document.getElementById("camera-form");
        form.reset();
        setFormError(document.getElementById("camera-form-error"), "");
        document.getElementById("camera-name").removeAttribute("aria-invalid");
        document.getElementById("camera-source").removeAttribute("aria-invalid");
        openDialog("camera-modal");
    });

    document.getElementById("open-person-modal-btn").addEventListener("click", () => {
        const form = document.getElementById("person-form");
        form.reset();
        setFormError(document.getElementById("person-form-error"), "");
        document.getElementById("person-name").removeAttribute("aria-invalid");
        document.getElementById("person-roll").removeAttribute("aria-invalid");
        openDialog("person-modal");
    });

    document.getElementById("detail-add-images-btn").addEventListener("click", () => {
        if (state.activeDetailPersonId) {
            closeDialog("person-detail-modal");
            openUploadDialog(state.activeDetailPersonId);
        }
    });

    document.getElementById("fullscreen-btn").addEventListener("click", () => {
        const stream = document.getElementById("selected-camera-stream");
        if (!stream || !stream.src) return;
        if (stream.requestFullscreen) stream.requestFullscreen();
        else if (stream.webkitRequestFullscreen) stream.webkitRequestFullscreen();
    });

    const streamEl = document.getElementById("selected-camera-stream");
    streamEl.addEventListener("error", () => {
        const camId = state.selectedCameraId;
        if (!camId || streamEl.hidden) return;
        streamEl.removeAttribute("src");
        delete streamEl.dataset.cameraId;
        window.setTimeout(() => {
            if (Number(state.selectedCameraId) === Number(camId)) {
                selectCamera(camId);
            }
        }, 2500);
    });

    document.getElementById("selected-remove-btn").addEventListener("click", () => {
        if (state.selectedCameraId) {
            removeCamera(state.selectedCameraId);
        }
    });

    document.getElementById("refresh-events-btn").addEventListener("click", () => {
        load();
    });

    const syncToggleBtn = document.getElementById("sync-toggle-btn");
    syncToggleBtn.addEventListener("click", () => {
        state.syncPaused = !state.syncPaused;
        syncToggleBtn.textContent = state.syncPaused ? "Resume Auto-Sync" : "Pause Auto-Sync";
        if (!state.syncPaused) {
            load();
        }
    });

    document.getElementById("people-filter-form").addEventListener("submit", (e) => e.preventDefault());
    document.getElementById("events-filter-form").addEventListener("submit", (e) => e.preventDefault());

    document.getElementById("people-search").addEventListener("input", (event) => {
        state.peopleQuery = event.target.value;
        renderPeople(state.people);
    });

    document.getElementById("event-type-filter").addEventListener("change", (event) => {
        state.eventTypeFilter = event.target.value;
        renderEvents(state.events);
    });

    const cameraForm = document.getElementById("camera-form");
    const cameraNameInput = document.getElementById("camera-name");
    const cameraSourceInput = document.getElementById("camera-source");
    const cameraFormError = document.getElementById("camera-form-error");

    [cameraNameInput, cameraSourceInput].forEach((input) => {
        input.addEventListener("input", () => {
            input.removeAttribute("aria-invalid");
            setFormError(cameraFormError, "");
        });
    });

    cameraForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const name = cameraNameInput.value.trim();
        const source = cameraSourceInput.value.trim();

        if (!name || !source) {
            if (!name) cameraNameInput.setAttribute("aria-invalid", "true");
            if (!source) cameraSourceInput.setAttribute("aria-invalid", "true");
            setFormError(cameraFormError, "Camera name and source are required.");
            (!name ? cameraNameInput : cameraSourceInput).focus();
            return;
        }

        const submitBtn = cameraForm.querySelector('button[type="submit"]');
        submitBtn.disabled = true;

        try {
            await apiJson("/api/cameras", "POST", { name, source });
            cameraForm.reset();
            closeDialog("camera-modal");
            state.lastSignatures.cameras = "";
            notify(`Camera "${name}" added.`, "success");
            await load();
        } catch (error) {
            setFormError(cameraFormError, error.message);
        } finally {
            submitBtn.disabled = false;
        }
    });

    const personForm = document.getElementById("person-form");
    const personNameInput = document.getElementById("person-name");
    const personRollInput = document.getElementById("person-roll");
    const personFormError = document.getElementById("person-form-error");

    [personNameInput, personRollInput].forEach((input) => {
        input.addEventListener("input", () => {
            input.removeAttribute("aria-invalid");
            setFormError(personFormError, "");
        });
    });

    personForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const name = personNameInput.value.trim();
        const rollNumber = personRollInput.value.trim();

        if (!name || !rollNumber) {
            if (!name) personNameInput.setAttribute("aria-invalid", "true");
            if (!rollNumber) personRollInput.setAttribute("aria-invalid", "true");
            setFormError(personFormError, "Person name and roll number are required.");
            (!name ? personNameInput : personRollInput).focus();
            return;
        }

        const submitBtn = personForm.querySelector('button[type="submit"]');
        submitBtn.disabled = true;

        try {
            await apiJson("/api/people", "POST", { name, roll_number: rollNumber });
            personForm.reset();
            closeDialog("person-modal");
            state.lastSignatures.people = "";
            notify(`Identity "${name}" created.`, "success");
            await load();
        } catch (error) {
            setFormError(personFormError, error.message);
        } finally {
            submitBtn.disabled = false;
        }
    });

    const uploadModal = document.getElementById("person-upload-modal");
    const uploadForm = document.getElementById("person-upload-form");
    const uploadInput = document.getElementById("person-images-input");
    const uploadPreview = document.getElementById("person-upload-preview");
    const uploadStatus = document.getElementById("person-upload-status");
    const uploadSubmit = document.getElementById("person-upload-submit");

    uploadModal.addEventListener("close", clearUploadPreview);

    uploadInput.addEventListener("change", () => {
        clearUploadPreview();
        Array.from(uploadInput.files || []).forEach((file) => {
            const url = URL.createObjectURL(file);
            state.previewObjectUrls.push(url);
            const item = document.createElement("div");
            item.className = "upload-preview-item";
            const img = document.createElement("img");
            img.src = url;
            img.alt = file.name;
            item.appendChild(img);
            uploadPreview.appendChild(item);
        });
    });

    uploadForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!state.activeUploadPersonId) return;

        if (!uploadInput.files || !uploadInput.files.length) {
            uploadStatus.textContent = "Please select at least one image.";
            uploadInput.focus();
            return;
        }

        const formData = new FormData();
        Array.from(uploadInput.files).forEach((file) => formData.append("images", file));

        uploadSubmit.disabled = true;
        uploadStatus.textContent = "Detecting 5-point landmarks and creating 512-D embeddings...";

        try {
            const response = await fetch(
                `/api/people/${state.activeUploadPersonId}/images`,
                { method: "POST", body: formData }
            );
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(data.error || "Image upload failed");
            }

            const added = data.added || [];
            const skipped = data.skipped || [];
            let msg = `${added.length} image(s) enrolled.`;
            if (skipped.length) {
                msg += ` ${skipped.length} skipped.`;
            }

            uploadStatus.textContent = msg;
            state.lastSignatures.people = "";
            notify(msg, "success");
            await load();
            window.setTimeout(() => closeDialog("person-upload-modal"), 900);
        } catch (error) {
            uploadStatus.textContent = error.message;
            notify(error.message, "error");
        } finally {
            uploadSubmit.disabled = false;
        }
    });

    load();
    startSyncLoop();
}

document.addEventListener("DOMContentLoaded", init);
