from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import torch
from src.graph.build_graph import create_hetero_graph
from src.graph.model import FinGuardGNN

app = FastAPI(title="FinGuard Enterprise Security Suite")

# Load graph & model on startup
data = create_hetero_graph()
model = FinGuardGNN(hidden_channels=32)
try:
    model.load_state_dict(torch.load("models/finguard_gnn.pt"))
except Exception:
    pass
model.eval()

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="en" class="dark">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>FinGuard AI | Live Intelligence Operating System</title>
        <!-- Tailwind CSS & Lucide Icons -->
        <script src="https://cdn.tailwindcss.com"></script>
        <script src="https://unpkg.com/lucide@latest"></script>
        <!-- Vis.js Network Engine -->
        <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
            body { font-family: 'Plus Jakarta Sans', sans-serif; background-color: #060913; }
            .glass-card { background: rgba(15, 23, 42, 0.65); backdrop-filter: blur(16px); border: 1px solid rgba(255, 255, 255, 0.07); }
            .glass-card:hover { border-color: rgba(6, 182, 212, 0.3); }
            .glow-cyan { box-shadow: 0 0 25px -5px rgba(6, 182, 212, 0.3); }
            .glow-rose { box-shadow: 0 0 25px -5px rgba(244, 63, 94, 0.3); }
            #network-container { width: 100%; height: 580px; background-color: #030712; border-radius: 0.75rem; }
            /* Custom Scrollbar */
            ::-webkit-scrollbar { width: 6px; }
            ::-webkit-scrollbar-track { background: #060913; }
            ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 4px; }
        </style>
    </head>
    <body class="text-slate-100 min-h-screen flex flex-col">

        <!-- Header Bar -->
        <header class="glass-card sticky top-0 z-50 px-8 py-3.5 flex items-center justify-between border-b border-slate-800/80">
            <div class="flex items-center gap-4">
                <div class="p-2.5 bg-gradient-to-tr from-cyan-500 to-indigo-600 rounded-xl glow-cyan">
                    <i data-lucide="shield-check" class="w-6 h-6 text-white"></i>
                </div>
                <div>
                    <div class="flex items-center gap-2">
                        <h1 class="text-xl font-extrabold tracking-tight text-white">FinGuard<span class="text-cyan-400">.AI</span></h1>
                        <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">v2.4 PRO</span>
                    </div>
                    <p class="text-xs text-slate-400 font-medium">Enterprise Heterogeneous Graph Neural Intelligence</p>
                </div>
            </div>

            <!-- Tabs Navigation -->
            <nav class="hidden md:flex items-center gap-2 bg-slate-900/80 p-1.5 rounded-xl border border-slate-800">
                <button onclick="switchTab('overview')" id="tab-btn-overview" class="px-4 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 text-slate-950 transition">
                    <i data-lucide="layout-dashboard" class="w-3.5 h-3.5 inline mr-1.5"></i> Overview
                </button>
                <button onclick="switchTab('graph')" id="tab-btn-graph" class="px-4 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white transition">
                    <i data-lucide="network" class="w-3.5 h-3.5 inline mr-1.5"></i> Graph Topology Visualizer
                </button>
                <button onclick="switchTab('alerts')" id="tab-btn-alerts" class="px-4 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white transition">
                    <i data-lucide="bell" class="w-3.5 h-3.5 inline mr-1.5"></i> Collusion Alerts
                </button>
            </nav>

            <!-- Time & Location Running Bar -->
            <div class="flex items-center gap-4">
                <div class="text-right">
                    <div class="flex items-center justify-end gap-1.5 text-xs font-bold text-slate-200" id="live-clock">--:--:--</div>
                    <div class="text-[10px] text-slate-400 flex items-center justify-end gap-1">
                        <i data-lucide="map-pin" class="w-3 h-3 text-cyan-400"></i> Chennai, IN (IST)
                    </div>
                </div>
                <a href="/docs" target="_blank" class="p-2 bg-slate-800 hover:bg-slate-700 rounded-lg border border-slate-700 text-slate-300 transition" title="API Docs">
                    <i data-lucide="code" class="w-4 h-4"></i>
                </a>
            </div>
        </header>

        <!-- Main Body Workspace -->
        <main class="flex-1 p-8 max-w-7xl mx-auto w-full space-y-8">

            <!-- SECTION 1: OVERVIEW DASHBOARD -->
            <div id="section-overview" class="space-y-8">
                <!-- Top Key Metrics -->
                <div class="grid grid-cols-1 md:grid-cols-4 gap-6">
                    <div class="glass-card p-5 rounded-2xl border-l-4 border-l-cyan-500">
                        <div class="flex items-center justify-between text-slate-400 text-xs font-semibold">
                            EVALUATED ACCOUNTS
                            <i data-lucide="users" class="w-4 h-4 text-cyan-400"></i>
                        </div>
                        <div class="text-3xl font-black mt-3 text-white">100</div>
                        <p class="text-[11px] text-slate-400 mt-1"><span class="text-emerald-400">+12.4%</span> node density this session</p>
                    </div>

                    <div class="glass-card p-5 rounded-2xl border-l-4 border-l-blue-500">
                        <div class="flex items-center justify-between text-slate-400 text-xs font-semibold">
                            TRANSACTION EDGES
                            <i data-lucide="arrow-right-left" class="w-4 h-4 text-blue-400"></i>
                        </div>
                        <div class="text-3xl font-black mt-3 text-white">1,000</div>
                        <p class="text-[11px] text-slate-400 mt-1">Multi-channel financial streams</p>
                    </div>

                    <div class="glass-card p-5 rounded-2xl border-l-4 border-l-purple-500">
                        <div class="flex items-center justify-between text-slate-400 text-xs font-semibold">
                            COMMUNICATION EDGES
                            <i data-lucide="message-square" class="w-4 h-4 text-purple-400"></i>
                        </div>
                        <div class="text-3xl font-black mt-3 text-white">300</div>
                        <p class="text-[11px] text-slate-400 mt-1">Chat & Voice metadata links</p>
                    </div>

                    <div class="glass-card p-5 rounded-2xl border-l-4 border-l-rose-500 glow-rose">
                        <div class="flex items-center justify-between text-slate-400 text-xs font-semibold">
                            HIGH RISK COLLUSION
                            <i data-lucide="alert-triangle" class="w-4 h-4 text-rose-400"></i>
                        </div>
                        <div class="text-3xl font-black mt-3 text-rose-400" id="stat-high-risk">0</div>
                        <p class="text-[11px] text-rose-300/80 mt-1" id="stat-high-risk-sub">Scanning GNN probabilities...</p>
                    </div>
                </div>

                <!-- Secondary Panel: AI Sensitivity Control & Recent Detections -->
                <div class="grid grid-cols-1 lg:grid-cols-3 gap-8">
                    <!-- Dynamic Model Threshold Control -->
                    <div class="glass-card p-6 rounded-2xl space-y-5">
                        <div>
                            <h3 class="text-base font-bold text-white flex items-center gap-2">
                                <i data-lucide="sliders" class="w-4 h-4 text-cyan-400"></i> Neural Risk Threshold
                            </h3>
                            <p class="text-xs text-slate-400 mt-1">Adjust sensitivity slider to flag lower probability collusion edges</p>
                        </div>

                        <div class="space-y-3 pt-2">
                            <div class="flex justify-between text-xs font-semibold">
                                <span>Sensitivity Cutoff:</span>
                                <span class="text-cyan-400 font-mono text-sm" id="threshold-val">0.25</span>
                            </div>
                            <input type="range" id="threshold-slider" min="0.05" max="0.95" step="0.05" value="0.25" oninput="updateThreshold(this.value)" class="w-full accent-cyan-400 cursor-pointer">
                            <div class="flex justify-between text-[10px] text-slate-400">
                                <span>0.05 (High Alerts)</span>
                                <span>0.50 (Standard)</span>
                                <span>0.95 (Strict)</span>
                            </div>
                        </div>

                        <div class="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
                            <div class="flex items-center gap-2 text-xs font-bold text-emerald-400">
                                <span class="w-2 h-2 rounded-full bg-emerald-400 animate-ping"></span>
                                Model Status: Active Engine
                            </div>
                            <p class="text-[11px] text-slate-400">PyTorch HeteroGNN is classifying edges live across both transaction and text message channels.</p>
                        </div>
                    </div>

                    <!-- Live Collusion Feed Panel -->
                    <div class="lg:col-span-2 glass-card p-6 rounded-2xl flex flex-col justify-between">
                        <div class="flex items-center justify-between mb-4">
                            <div>
                                <h3 class="text-base font-bold text-white flex items-center gap-2">
                                    <i data-lucide="activity" class="w-4 h-4 text-rose-400"></i> Live Risk Detection Feed
                                </h3>
                                <p class="text-xs text-slate-400">Real-time edge classification output</p>
                            </div>
                            <button onclick="fetchModelData()" class="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg border border-slate-700 transition flex items-center gap-1.5">
                                <i data-lucide="refresh-cw" class="w-3.5 h-3.5"></i> Sync Model
                            </button>
                        </div>

                        <div id="overview-alerts-feed" class="space-y-3 max-h-[320px] overflow-y-auto pr-2">
                            <!-- Injected by JavaScript -->
                        </div>
                    </div>
                </div>
            </div>

            <!-- SECTION 2: DEDICATED GRAPH TOPOLOGY VISUALIZER -->
            <div id="section-graph" class="hidden space-y-6">
                <div class="glass-card p-6 rounded-2xl space-y-4">
                    <div class="flex flex-col md:flex-row md:items-center justify-between gap-4">
                        <div>
                            <h2 class="text-xl font-bold text-white flex items-center gap-2">
                                <i data-lucide="network" class="w-5 h-5 text-cyan-400"></i> Dedicated Heterogeneous Graph Visualizer
                            </h2>
                            <p class="text-xs text-slate-400">Explore entity connections, drag nodes to isolate risk networks, and inspect interaction pathways.</p>
                        </div>
                        <div class="flex items-center gap-4 text-xs font-semibold">
                            <span class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full bg-cyan-400"></span> User Node</span>
                            <span class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full bg-rose-500"></span> Flagged Collusion Edge</span>
                            <span class="flex items-center gap-1.5"><span class="w-3 h-3 rounded-full bg-slate-700"></span> Normal Interaction</span>
                        </div>
                    </div>

                    <!-- Main Canvas Container -->
                    <div id="network-container" class="border border-slate-800"></div>
                </div>
            </div>

            <!-- SECTION 3: ALL ALERTS LIST TAB -->
            <div id="section-alerts" class="hidden space-y-6">
                <div class="glass-card p-6 rounded-2xl space-y-4">
                    <h2 class="text-xl font-bold text-white flex items-center gap-2">
                        <i data-lucide="bell" class="w-5 h-5 text-rose-400"></i> Full Security & Risk Log
                    </h2>
                    <p class="text-xs text-slate-400">Complete breakdown of evaluated communication links sorted by risk score.</p>
                    <div id="full-alerts-list" class="space-y-3">
                        <!-- Injected by JS -->
                    </div>
                </div>
            </div>

        </main>

        <!-- Dynamic Javascript logic -->
        <script>
            lucide.createIcons();
            let network = null;
            let rawDataCache = [];
            let currentThreshold = 0.25;

            // Live Clock
            function updateClock() {
                const now = new Date();
                const timeStr = now.toLocaleTimeString('en-US', { hour12: false });
                document.getElementById('live-clock').innerText = timeStr + ' IST';
            }
            setInterval(updateClock, 1000);
            updateClock();

            // Tab Switcher Logic
            function switchTab(tabName) {
                const sections = ['overview', 'graph', 'alerts'];
                sections.forEach(s => {
                    document.getElementById(`section-${s}`).classList.add('hidden');
                    const btn = document.getElementById(`tab-btn-${s}`);
                    btn.classList.remove('bg-cyan-500', 'text-slate-950');
                    btn.classList.add('text-slate-400');
                });

                document.getElementById(`section-${tabName}`).classList.remove('hidden');
                const activeBtn = document.getElementById(`tab-btn-${tabName}`);
                activeBtn.classList.add('bg-cyan-500', 'text-slate-950');
                activeBtn.classList.remove('text-slate-400');

                if (tabName === 'graph' && network) {
                    setTimeout(() => network.redraw(), 100);
                }
            }

            function updateThreshold(val) {
                currentThreshold = parseFloat(val);
                document.getElementById('threshold-val').innerText = currentThreshold.toFixed(2);
                renderDashboardData();
            }

            async function fetchModelData() {
                try {
                    const response = await fetch('/predict');
                    const res = await response.json();
                    rawDataCache = res.sample_detections;
                    renderDashboardData();
                } catch (err) {
                    console.error("Error fetching model data:", err);
                }
            }

            function renderDashboardData() {
                if (!rawDataCache || rawDataCache.length === 0) return;

                let highRiskCount = 0;

                // Render Overview Feed
                const overviewFeed = document.getElementById('overview-alerts-feed');
                const fullAlertsList = document.getElementById('full-alerts-list');
                overviewFeed.innerHTML = '';
                fullAlertsList.innerHTML = '';

                rawDataCache.forEach(item => {
                    const isHigh = item.risk_score >= currentThreshold;
                    if (isHigh) highRiskCount++;

                    const card = document.createElement('div');
                    card.className = `p-4 rounded-xl border ${isHigh ? 'bg-rose-500/10 border-rose-500/30 glow-rose' : 'bg-slate-900/60 border-slate-800'} transition flex items-center justify-between`;
                    
                    card.innerHTML = `
                        <div class="flex items-center gap-4">
                            <div class="p-2.5 rounded-lg ${isHigh ? 'bg-rose-500/20 text-rose-400' : 'bg-slate-800 text-slate-400'}">
                                <i data-lucide="${isHigh ? 'shield-alert' : 'shield'}" class="w-5 h-5"></i>
                            </div>
                            <div>
                                <div class="text-sm font-bold text-white flex items-center gap-2">
                                    <span>${item.source_node}</span>
                                    <i data-lucide="arrow-right" class="w-3.5 h-3.5 text-slate-500"></i>
                                    <span>${item.target_node}</span>
                                </div>
                                <div class="text-xs text-slate-400 mt-0.5">Edge ID: #${item.edge_id} • Communication Channel</div>
                            </div>
                        </div>

                        <div class="text-right">
                            <div class="text-sm font-black ${isHigh ? 'text-rose-400' : 'text-emerald-400'}">
                                ${(item.risk_score * 100).toFixed(1)}% RISK
                            </div>
                            <span class="px-2 py-0.5 rounded text-[10px] font-bold ${isHigh ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/10 text-emerald-400'}">
                                ${isHigh ? 'COLLUSION FLAG' : 'NORMAL'}
                            </span>
                        </div>
                    `;

                    overviewFeed.appendChild(card.cloneNode(true));
                    fullAlertsList.appendChild(card);
                });

                document.getElementById('stat-high-risk').innerText = highRiskCount;
                document.getElementById('stat-high-risk-sub').innerText = `Flags at threshold ≥ ${currentThreshold.toFixed(2)}`;

                lucide.createIcons();
                renderGraph();
            }

            function renderGraph() {
                const nodeSet = new Set();
                const edges = [];

                rawDataCache.forEach(d => {
                    nodeSet.add(d.source_node);
                    nodeSet.add(d.target_node);

                    const isHigh = d.risk_score >= currentThreshold;
                    edges.push({
                        from: d.source_node,
                        to: d.target_node,
                        color: { color: isHigh ? '#f43f5e' : '#334155' },
                        width: isHigh ? 3 : 1,
                        title: `Risk Probability: ${(d.risk_score * 100).toFixed(2)}%`
                    });
                });

                const nodes = Array.from(nodeSet).map(id => ({
                    id: id,
                    label: id,
                    shape: 'dot',
                    size: 16,
                    color: { background: '#06b6d4', border: '#22d3ee' },
                    font: { color: '#f8fafc', size: 11, face: 'Plus Jakarta Sans' }
                }));

                const container = document.getElementById('network-container');
                const graphData = { nodes: new vis.DataSet(nodes), edges: new vis.DataSet(edges) };
                const options = {
                    physics: { barnesHut: { springLength: 100, springConstant: 0.04 } },
                    interaction: { hover: true, zoomView: true, dragNodes: true }
                };

                if (network) network.destroy();
                network = new vis.Network(container, graphData, options);
            }

            window.onload = fetchModelData;
        </script>
    </body>
    </html>
    """

@app.get("/predict")
def predict_risk():
    x_dict = {'user': data['user'].x}
    edge_index_dict = {
        ('user', 'TRANSACTED_WITH', 'user'): data['user', 'TRANSACTED_WITH', 'user'].edge_index,
        ('user', 'COMMUNICATED_WITH', 'user'): data['user', 'COMMUNICATED_WITH', 'user'].edge_index
    }
    comm_edges = data['user', 'COMMUNICATED_WITH', 'user'].edge_index
    
    with torch.no_grad():
        node_embeddings = model(x_dict, edge_index_dict)
        risk_scores = model.predict_edge_risk(node_embeddings['user'], comm_edges).flatten().tolist()
        
    results = []
    for idx in range(min(20, len(risk_scores))):
        src = int(comm_edges[0][idx])
        dst = int(comm_edges[1][idx])
        score = round(float(risk_scores[idx]), 4)
        results.append({
            "edge_id": idx,
            "source_node": f"USR_{1000 + src}",
            "target_node": f"USR_{1000 + dst}",
            "risk_score": score,
            "status": "COLLUSION_FLAG" if score >= 0.25 else "NORMAL"
        })
        
    return {"total_evaluated_edges": len(risk_scores), "sample_detections": results}