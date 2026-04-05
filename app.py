import streamlit as st
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ── Palette ────────────────────────────────────────────────────────────────────
COMMUNITY_PALETTE = [
    '#00e5ff', '#ff3366', '#00ff88', '#b44fff',
    '#ff8c00', '#f9e04b', '#1de9b6', '#e040fb',
    '#76ff03', '#ff6d00'
]

MAJOR_COLORS = {
    'Engineering':  '#00e5ff',
    'Sciences':     '#ff3366',
    'Arts':         '#00ff88',
    'Business':     '#ff8c00',
    'Medicine':     '#b44fff',
}

YEAR_COLORS = {
    'Freshman':  '#f9e04b',
    'Sophomore': '#1de9b6',
    'Junior':    '#00e5ff',
    'Senior':    '#ff3366',
}

# ── Network builders ────────────────────────────────────────────────────────────
@st.cache_data
def build_network(N, m, model, seed=42):
    if model == 'Barabási–Albert (Scale-free)':
        G = nx.barabasi_albert_graph(N, m, seed=seed)
    elif model == 'Watts–Strogatz (Small-world)':
        k = max(2, m * 2)
        G = nx.watts_strogatz_graph(N, k, 0.3, seed=seed)
    else:
        G = nx.erdos_renyi_graph(N, m / N * 2, seed=seed)
    return G


@st.cache_data
def assign_attributes(N, m, model, seed=42):
    G = build_network(N, m, model, seed)
    rng = np.random.default_rng(seed)
    majors = list(MAJOR_COLORS.keys())
    years  = list(YEAR_COLORS.keys())
    attrs  = {}
    for node in G.nodes():
        attrs[node] = {
            'major': rng.choice(majors),
            'year':  rng.choice(years),
            'gpa':   round(float(rng.uniform(2.0, 4.0)), 2),
        }
    nx.set_node_attributes(G, attrs)
    return G


# ── Centrality & metrics ────────────────────────────────────────────────────────
@st.cache_data
def compute_metrics(N, m, model, seed=42):
    G = assign_attributes(N, m, model, seed)
    deg  = dict(G.degree())
    bet  = nx.betweenness_centrality(G, normalized=True)
    clo  = nx.closeness_centrality(G)
    clust = nx.clustering(G)
    try:
        eig = nx.eigenvector_centrality(G, max_iter=500)
    except Exception:
        eig = {n: 0.0 for n in G.nodes()}
    return G, deg, bet, clo, clust, eig


# ── Community detection ─────────────────────────────────────────────────────────
def detect_communities(G):
    """Louvain-style via greedy modularity."""
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        comms = list(greedy_modularity_communities(G))
    except Exception:
        comms = [set(G.nodes())]
    return comms


# ── Figures ─────────────────────────────────────────────────────────────────────
def make_network_fig(G, color_by='Community', communities=None):
    pos = nx.spring_layout(G, seed=42, k=1.2 / np.sqrt(G.number_of_nodes()))

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.4, color='rgba(200,200,200,0.25)'),
        mode='lines', hoverinfo='none'
    )

    traces = [edge_trace]

    if color_by == 'Community' and communities:
        for ci, comm in enumerate(communities):
            col = COMMUNITY_PALETTE[ci % len(COMMUNITY_PALETTE)]
            xs = [pos[n][0] for n in comm if n in pos]
            ys = [pos[n][1] for n in comm if n in pos]
            degs = [G.degree(n) for n in comm if n in pos]
            labels = [
                f"Student {n}<br>Major: {G.nodes[n].get('major','?')}<br>"
                f"Year: {G.nodes[n].get('year','?')}<br>"
                f"GPA: {G.nodes[n].get('gpa','?')}<br>Degree: {G.degree(n)}"
                for n in comm if n in pos
            ]
            traces.append(go.Scatter(
                x=xs, y=ys, mode='markers',
                marker=dict(size=[4 + d * 0.8 for d in degs], color=col,
                            line=dict(width=0.5, color='white')),
                name=f'Community {ci+1}',
                text=labels, hoverinfo='text'
            ))

    elif color_by == 'Major':
        for major, col in MAJOR_COLORS.items():
            nodes = [n for n in G.nodes() if G.nodes[n].get('major') == major]
            xs = [pos[n][0] for n in nodes]
            ys = [pos[n][1] for n in nodes]
            degs = [G.degree(n) for n in nodes]
            labels = [
                f"Student {n}<br>Major: {major}<br>"
                f"Year: {G.nodes[n].get('year','?')}<br>GPA: {G.nodes[n].get('gpa','?')}"
                for n in nodes
            ]
            traces.append(go.Scatter(
                x=xs, y=ys, mode='markers',
                marker=dict(size=[4 + d * 0.8 for d in degs], color=col,
                            line=dict(width=0.5, color='white')),
                name=major, text=labels, hoverinfo='text'
            ))

    elif color_by == 'Year':
        for year, col in YEAR_COLORS.items():
            nodes = [n for n in G.nodes() if G.nodes[n].get('year') == year]
            xs = [pos[n][0] for n in nodes]
            ys = [pos[n][1] for n in nodes]
            degs = [G.degree(n) for n in nodes]
            traces.append(go.Scatter(
                x=xs, y=ys, mode='markers',
                marker=dict(size=[4 + d * 0.8 for d in degs], color=col,
                            line=dict(width=0.5, color='white')),
                name=year, hoverinfo='name'
            ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Student Friendship Network — coloured by {color_by}",
        showlegend=True,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=520,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(font=dict(size=11)),
    )
    return fig


def make_degree_dist_fig(deg_dict):
    vals = sorted(deg_dict.values())
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=vals, nbinsx=30,
        marker_color='#00e5ff', opacity=0.85, name='Degree'
    ))
    fig.update_layout(
        title='Degree Distribution',
        xaxis_title='Degree (# Friendships)',
        yaxis_title='Count',
        height=350,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def make_centrality_fig(bet, clo, eig):
    nodes = list(bet.keys())
    df = pd.DataFrame({
        'Node': nodes,
        'Betweenness': [bet[n] for n in nodes],
        'Closeness':   [clo[n] for n in nodes],
        'Eigenvector': [eig[n] for n in nodes],
    })
    fig = go.Figure()
    for col, color in zip(['Betweenness', 'Closeness', 'Eigenvector'],
                           ['#ff3366', '#00ff88', '#b44fff']):
        fig.add_trace(go.Box(y=df[col], name=col, marker_color=color))
    fig.update_layout(
        title='Centrality Distributions',
        yaxis_title='Score',
        height=380,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def make_community_bar(communities, G):
    rows = []
    for ci, comm in enumerate(communities):
        major_counts = defaultdict(int)
        for n in comm:
            major_counts[G.nodes[n].get('major', 'Unknown')] += 1
        rows.append({'Community': f'C{ci+1}', 'Size': len(comm),
                     **dict(major_counts)})
    df = pd.DataFrame(rows).fillna(0)
    majors = list(MAJOR_COLORS.keys())
    fig = go.Figure()
    for maj, col in MAJOR_COLORS.items():
        if maj in df.columns:
            fig.add_trace(go.Bar(
                x=df['Community'], y=df[maj],
                name=maj, marker_color=col
            ))
    fig.update_layout(
        barmode='stack',
        title='Community Composition by Major',
        xaxis_title='Community',
        yaxis_title='# Students',
        height=380,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def make_connectivity_fig(G, communities):
    """Inter-community edge heatmap."""
    n = len(communities)
    matrix = np.zeros((n, n))
    node_to_comm = {}
    for ci, comm in enumerate(communities):
        for node in comm:
            node_to_comm[node] = ci
    for u, v in G.edges():
        cu, cv = node_to_comm.get(u, 0), node_to_comm.get(v, 0)
        matrix[cu][cv] += 1
        if cu != cv:
            matrix[cv][cu] += 1

    labels = [f'C{i+1}' for i in range(n)]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=labels, y=labels,
        colorscale='Viridis', showscale=True
    ))
    fig.update_layout(
        title='Inter-Community Connectivity (Edge Count)',
        height=420,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig


# ── Streamlit UI ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="College Friendship Network", layout="wide")
st.title("🎓 College Friendship Network Model")
st.write("Graph Metrics + Connectivity Analysis on student social networks with community detection")

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Network Parameters")
    col1, col2 = st.columns(2)
    with col1:
        N = st.slider("Students (N)", 80, 500, 200, step=20)
        m = st.slider("Edges (m)", 2, 8, 3)
    with col2:
        model = st.selectbox(
            "Network Model",
            ['Barabási–Albert (Scale-free)',
             'Watts–Strogatz (Small-world)',
             'Erdős–Rényi (Random)'],
        )
        color_by = st.selectbox("Colour nodes by", ['Community', 'Major', 'Year'])

    st.subheader("🔍 Analysis Options")
    show_top_k = st.slider("Top-K influential students", 3, 20, 10)
    show_hubs  = st.checkbox("Highlight hubs (top degree)", value=True)
    run_btn    = st.button("🔎 Analyse Network", use_container_width=True)

# ── Run ─────────────────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Building network & running analysis…"):
        G, deg, bet, clo, clust, eig = compute_metrics(N, m, model)
        communities = detect_communities(G)

        # Summary stats
        avg_deg   = np.mean(list(deg.values()))
        density   = nx.density(G)
        avg_clust = np.mean(list(clust.values()))
        try:
            avg_path = nx.average_shortest_path_length(G)
        except Exception:
            # Graph may be disconnected
            largest_cc = G.subgraph(max(nx.connected_components(G), key=len))
            avg_path   = nx.average_shortest_path_length(largest_cc)

        is_conn   = nx.is_connected(G)
        num_comms = len(communities)

        st.session_state.update(
            G=G, deg=deg, bet=bet, clo=clo, clust=clust, eig=eig,
            communities=communities, color_by=color_by, show_top_k=show_top_k,
            stats=dict(avg_deg=avg_deg, density=density, avg_clust=avg_clust,
                       avg_path=avg_path, is_conn=is_conn, num_comms=num_comms,
                       N=G.number_of_nodes(), E=G.number_of_edges())
        )
    st.success("Analysis complete!")

# ── Dashboard ───────────────────────────────────────────────────────────────────
if 'G' in st.session_state:
    G          = st.session_state['G']
    deg        = st.session_state['deg']
    bet        = st.session_state['bet']
    clo        = st.session_state['clo']
    clust      = st.session_state['clust']
    eig        = st.session_state['eig']
    comms      = st.session_state['communities']
    color_by   = st.session_state['color_by']
    show_top_k = st.session_state['show_top_k']
    stats      = st.session_state['stats']

    # ── KPI cards ──
    kc = st.columns(6)
    kpis = [
        ("👥 Students",      f"{stats['N']}"),
        ("🤝 Friendships",   f"{stats['E']}"),
        ("📊 Avg Degree",    f"{stats['avg_deg']:.2f}"),
        ("🌐 Density",       f"{stats['density']:.4f}"),
        ("🔗 Avg Path Len",  f"{stats['avg_path']:.2f}"),
        ("🏘️ Communities",   f"{stats['num_comms']}"),
    ]
    for col, (label, val) in zip(kc, kpis):
        col.metric(label, val)

    st.divider()

    # ── Tabs ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🕸️ Network", "📈 Metrics", "🏘️ Communities", "🔗 Connectivity", "🏆 Top Students"]
    )

    with tab1:
        fig_net = make_network_fig(G, color_by, comms)
        st.plotly_chart(fig_net, use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            connected_txt = "✅ Fully Connected" if stats['is_conn'] else "⚠️ Disconnected"
            st.info(f"**Connectivity:** {connected_txt}")
        with col_b:
            st.info(f"**Avg Clustering Coefficient:** {stats['avg_clust']:.4f}")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_degree_dist_fig(deg), use_container_width=True)
        with c2:
            st.plotly_chart(make_centrality_fig(bet, clo, eig), use_container_width=True)

        # Node-level table
        st.subheader("Node-level Metrics")
        df_nodes = pd.DataFrame({
            'Student ID':   list(deg.keys()),
            'Major':        [G.nodes[n].get('major', '') for n in deg],
            'Year':         [G.nodes[n].get('year', '')  for n in deg],
            'GPA':          [G.nodes[n].get('gpa', '')   for n in deg],
            'Degree':       [deg[n]   for n in deg],
            'Betweenness':  [round(bet[n], 4)  for n in deg],
            'Closeness':    [round(clo[n], 4)  for n in deg],
            'Clustering':   [round(clust[n], 4) for n in deg],
            'Eigenvector':  [round(eig[n], 4)  for n in deg],
        }).sort_values('Degree', ascending=False).reset_index(drop=True)
        st.dataframe(df_nodes, use_container_width=True, height=320)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_community_bar(comms, G), use_container_width=True)
        with c2:
            # Community summary table
            rows = []
            for ci, comm in enumerate(comms):
                degs  = [deg[n] for n in comm]
                rows.append({
                    'Community':    f'C{ci+1}',
                    'Size':         len(comm),
                    'Avg Degree':   round(np.mean(degs), 2),
                    'Max Degree':   max(degs),
                    'Top Major':    pd.Series([G.nodes[n].get('major') for n in comm]).mode()[0],
                })
            df_comm = pd.DataFrame(rows)
            st.subheader("Community Summary")
            st.dataframe(df_comm, use_container_width=True)

            mod = nx.algorithms.community.quality.modularity(G, comms)
            st.metric("Modularity Score", f"{mod:.4f}",
                      help="Closer to 1 = stronger community structure")

    with tab4:
        st.plotly_chart(make_connectivity_fig(G, comms), use_container_width=True)

        # Cross-community friendship ratio
        cross = sum(1 for u, v in G.edges()
                    if any(u in c for c in comms) and
                    next((i for i, c in enumerate(comms) if u in c), -1) !=
                    next((i for i, c in enumerate(comms) if v in c), -1))
        total = G.number_of_edges()
        ratio = cross / total if total else 0
        c1, c2 = st.columns(2)
        c1.metric("Cross-community Friendships", f"{cross}",
                  help="Edges bridging different communities")
        c2.metric("Cross-community Ratio", f"{ratio:.2%}",
                  help="Share of all friendships that bridge communities")

    with tab5:
        k = show_top_k
        st.subheader(f"Top-{k} Most Influential Students")
        top_bet = sorted(bet.items(), key=lambda x: x[1], reverse=True)[:k]
        top_deg = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:k]
        top_eig = sorted(eig.items(), key=lambda x: x[1], reverse=True)[:k]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 🌉 By Betweenness")
            df_b = pd.DataFrame(top_bet, columns=['Student ID', 'Score'])
            df_b['Major'] = df_b['Student ID'].map(lambda n: G.nodes[n].get('major', ''))
            st.dataframe(df_b, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("#### 🔗 By Degree")
            df_d = pd.DataFrame(top_deg, columns=['Student ID', 'Degree'])
            df_d['Major'] = df_d['Student ID'].map(lambda n: G.nodes[n].get('major', ''))
            st.dataframe(df_d, use_container_width=True, hide_index=True)
        with c3:
            st.markdown("#### 🚀 By Eigenvector")
            df_e = pd.DataFrame(top_eig, columns=['Student ID', 'Score'])
            df_e['Major'] = df_e['Student ID'].map(lambda n: G.nodes[n].get('major', ''))
            st.dataframe(df_e, use_container_width=True, hide_index=True)

        # Hub highlight bar chart
        if show_top_k:
            hub_ids   = [str(n) for n, _ in top_deg]
            hub_degs  = [d for _, d in top_deg]
            hub_cols  = [MAJOR_COLORS.get(G.nodes[int(n)].get('major', ''), '#00e5ff') for n in hub_ids]
            fig_hub = go.Figure(go.Bar(
                x=hub_ids, y=hub_degs,
                marker_color=hub_cols,
                text=hub_degs, textposition='outside'
            ))
            fig_hub.update_layout(
                title=f'Top-{k} Hub Students by Degree',
                xaxis_title='Student ID',
                yaxis_title='# Friendships',
                height=360,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig_hub, use_container_width=True)

st.markdown("---")
st.markdown(
    "**Key:** Nodes = students · Edges = friendships · "
    "Community detection via Greedy Modularity · "
    "Network models: Barabási–Albert, Watts–Strogatz, Erdős–Rényi"
)
