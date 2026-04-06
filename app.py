import streamlit as st
import sys
import os
import json
import uuid
import csv
import io
from datetime import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

# Streamlit Cloud: injeta segredos como variáveis de ambiente
for _key in ["ANTHROPIC_API_KEY", "TAVILY_API_KEY", "ANTHROPIC_MODEL", "TEMPERATURE"]:
    if _key in st.secrets and not os.environ.get(_key):
        os.environ[_key] = st.secrets[_key]

from main import app as workflow, MAX_RETRIES

# ─── PERSISTÊNCIA ────────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(os.path.dirname(__file__), "data")
CLIENTS_FILE = os.path.join(DATA_DIR, "clients.json")
HISTORY_FILE = os.path.join(DATA_DIR, "history.json")
os.makedirs(DATA_DIR, exist_ok=True)

def load_clients():
    if not os.path.exists(CLIENTS_FILE):
        return []
    with open(CLIENTS_FILE, encoding="utf-8") as f:
        return json.load(f).get("clients", [])

def save_clients(clients):
    with open(CLIENTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"clients": clients}, f, ensure_ascii=False, indent=2)

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, encoding="utf-8") as f:
        return json.load(f).get("history", [])

def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"history": history}, f, ensure_ascii=False, indent=2)

def serialize_resultado(resultado):
    out = {}
    for k, v in resultado.items():
        if v is not None and hasattr(v, "model_dump"):
            out[k] = v.model_dump()
        elif v is not None and hasattr(v, "dict"):
            out[k] = v.dict()
        else:
            out[k] = v
    return out

# ─── PARSE DE ARQUIVO DE ANÚNCIOS ────────────────────────────────────────────────
def parse_ads_file(uploaded_file):
    """
    Aceita CSV ou Excel do Google Ads (relatório de performance) ou do próprio
    Dutra Tráfego (ads_editor_*.csv). Retorna (texto_formatado, dataframe).
    """
    try:
        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file, dtype=str)
        else:
            # Tenta UTF-8 primeiro, cai para latin-1 (padrão do Google Ads em PT)
            raw_bytes = uploaded_file.read()
            for enc in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    raw_text = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue

            # Detecta linha real do cabeçalho (Google Ads coloca metadados no topo)
            lines = raw_text.splitlines()
            header_row = 0
            max_cols = 0
            for i, line in enumerate(lines):
                n_cols = len(next(csv.reader([line])))
                if n_cols > max_cols:
                    max_cols = n_cols
                    header_row = i

            df = pd.read_csv(
                io.StringIO(raw_text),
                dtype=str,
                skiprows=header_row,
                on_bad_lines="skip",
            )
    except Exception as e:
        return None, None, str(e)

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")

    # Mapeamento de colunas de métricas (EN → PT, nomes do Google Ads)
    METRICAS = {
        "Impressions": "Impressões",
        "Clicks": "Cliques",
        "CTR": "CTR",
        "Avg. CPC": "CPC médio",
        "Cost": "Custo",
        "Conversions": "Conv.",
        "Conv. rate": "Taxa conv.",
        "Cost / conv.": "Custo/conv.",
        # Nomes em PT (interface em português)
        "Impressões": "Impressões",
        "Cliques": "Cliques",
        "Taxa de cliques": "CTR",
        "CPC médio": "CPC médio",
        "Custo": "Custo",
        "Conversões": "Conv.",
        "Taxa de conv.": "Taxa conv.",
    }

    linhas = []
    for _, row in df.iterrows():
        partes = []

        # Identificar campanhas/grupos se existirem
        info = []
        for col in ["Campaign", "Campanha", "Ad Group", "Grupo de anúncios"]:
            if col in df.columns and pd.notna(row.get(col)) and str(row[col]).strip():
                info.append(str(row[col]).strip())

        # Headlines (formato Dutra Tráfego / Ads Editor)
        titulos = []
        for i in range(1, 16):
            col = f"Headline {i}"
            v   = row.get(col, "")
            if pd.notna(v) and str(v).strip() and str(v).strip().lower() != "nan":
                titulos.append(str(v).strip())

        # Descriptions
        descs = []
        for i in range(1, 7):
            col = f"Description {i}"
            v   = row.get(col, "")
            if pd.notna(v) and str(v).strip() and str(v).strip().lower() != "nan":
                descs.append(str(v).strip())

        # Texto livre de anúncio (relatório do Google Ads que une tudo num campo "Ad")
        ad_text = ""
        for col in ["Ad", "Anúncio", "Responsive search ad"]:
            if col in df.columns and pd.notna(row.get(col)):
                ad_text = str(row[col]).strip()
                break

        # Métricas
        metricas = []
        for col_orig, col_pt in METRICAS.items():
            v = row.get(col_orig, "")
            if pd.notna(v) and str(v).strip() and str(v).strip() not in ("--", "-", "nan"):
                metricas.append(f"{col_pt}: {str(v).strip()}")

        # Monta linha apenas se tiver conteúdo útil
        if not titulos and not descs and not ad_text:
            continue

        if info:
            partes.append(" › ".join(info))
        if titulos:
            partes.append("Títulos: " + " | ".join(titulos))
        if descs:
            partes.append("Descrições: " + " | ".join(descs))
        if ad_text and not titulos:
            partes.append(f"Anúncio: {ad_text}")
        if metricas:
            partes.append(", ".join(metricas))

        linhas.append("\n".join(partes))

    texto = "\n\n---\n\n".join(linhas)
    return texto, df, None

# ─── EXPORTS ─────────────────────────────────────────────────────────────────────
def build_txt_export(all_resultados, cliente=""):
    linhas = []
    if cliente:
        linhas.append(f"CLIENTE: {cliente}\n")
    for item in all_resultados:
        grupo     = item["grupo"]
        resultado = item["resultado"]
        if grupo:
            linhas += ["", "=" * 50, f"GRUPO DE ANÚNCIO: {grupo}", "=" * 50, ""]
        analise = resultado.get("analise_competitiva", "")
        if analise:
            linhas += ["=" * 50, "INTELIGÊNCIA COMPETITIVA", "=" * 50, analise, ""]
        ideias = (resultado.get("anuncios_gerados") or {}).get("ideias", [])
        for idx, ideia in enumerate(ideias):
            linhas += [
                "=" * 50,
                f"IDEIA {idx+1} | {ideia['foco']} | {ideia['intencao']}",
                "=" * 50,
                "TÍTULOS:",
            ]
            for t in ideia["titulos"]:
                linhas.append(f"  [{len(t)}/30] {t}")
            linhas.append("DESCRIÇÕES:")
            for d in ideia["descricoes"]:
                linhas.append(f"  [{len(d)}/90] {d}")
            linhas.append("")
        ext = resultado.get("extensoes")
        if ext:
            linhas.append("SITELINKS:")
            for sl in ext["sitelinks"]:
                linhas.append(f"  {sl['titulo']} | {sl['descricao1']} | {sl['descricao2']} | {sl['url_path']}")
            linhas.append(f"\nCALLOUTS: {' · '.join(ext['callouts'])}")
            linhas.append(f"SNIPPET [{ext['snippet_cabecalho']}]: {' | '.join(ext['snippet_valores'])}\n")
        neg = resultado.get("keywords_negativas")
        if neg:
            linhas.append(f"KEYWORDS NEGATIVAS:\n  {', '.join(neg['keywords'])}")
    return "\n".join(linhas)

def build_csv_export(all_resultados, cliente="", lp_url=""):
    output = io.StringIO()
    fieldnames = [
        "Campaign", "Ad Group", "Ad Type",
        "Headline 1", "Headline 2", "Headline 3", "Headline 4", "Headline 5", "Headline 6",
        "Description 1", "Description 2", "Description 3", "Description 4", "Description 5", "Description 6",
        "Final URL",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    campaign_name = cliente or "Campanha"
    for item in all_resultados:
        grupo     = item["grupo"]
        resultado = item["resultado"]
        ag_name   = grupo or cliente or "Ad Group 1"
        ideias    = (resultado.get("anuncios_gerados") or {}).get("ideias", [])
        for ideia in ideias:
            row = {
                "Campaign": campaign_name,
                "Ad Group": ag_name,
                "Ad Type": "Responsive search ad",
                "Final URL": lp_url or "",
            }
            for i, t in enumerate(ideia["titulos"][:6], 1):
                row[f"Headline {i}"] = t
            for i, d in enumerate(ideia["descricoes"][:6], 1):
                row[f"Description {i}"] = d
            writer.writerow(row)
    return output.getvalue()

# ─── RENDER RESULTADOS ────────────────────────────────────────────────────────────
def render_results(all_resultados, cliente="", lp_url="", entry_id=None):
    titulo_cliente = f" — {cliente}" if cliente else ""
    st.markdown(f'<p class="section-title">Anúncios gerados{titulo_cliente}</p>', unsafe_allow_html=True)

    for item in all_resultados:
        grupo     = item["grupo"]
        resultado = item["resultado"]

        if grupo:
            st.markdown(f"**Grupo · {grupo}**")

        erros = resultado.get("erros_validacao", "") or resultado.get("erros_politica", "")
        if erros:
            st.warning(f"Atenção: alguns itens podem ter pendências após {MAX_RETRIES} tentativas.")

        analise = resultado.get("analise_competitiva", "")
        if analise:
            st.markdown('<p class="section-title">Inteligência Competitiva</p>', unsafe_allow_html=True)
            with st.expander("Ver análise da SERP e dos seus anúncios", expanded=False):
                st.markdown(analise)

        ideias = (resultado.get("anuncios_gerados") or {}).get("ideias", [])
        prefix = f"{entry_id}_{grupo}_" if entry_id else f"live_{grupo}_"
        for idx, ideia in enumerate(ideias):
            with st.expander(f"Ideia {idx+1}  ·  {ideia['foco']}  ·  {ideia['intencao']}", expanded=True):
                col_t, col_d = st.columns(2)
                with col_t:
                    st.markdown("**Títulos** *(máx 30 chars)*")
                    for t in ideia["titulos"]:
                        chars = len(t)
                        cls  = "char-ok" if chars <= 30 else "char-warn"
                        icon = "✅" if chars <= 30 else "❌"
                        st.markdown(f"{icon} `{t}` &nbsp; <span class='{cls}'>{chars}/30</span>", unsafe_allow_html=True)
                with col_d:
                    st.markdown("**Descrições** *(55–90 chars)*")
                    for d in ideia["descricoes"]:
                        chars = len(d)
                        ok   = 60 <= chars <= 90
                        cls  = "char-ok" if ok else "char-warn"
                        icon = "✅" if ok else "❌"
                        st.markdown(f"{icon} `{d}` &nbsp; <span class='{cls}'>{chars}/90</span>", unsafe_allow_html=True)

        ext = resultado.get("extensoes")
        if ext:
            st.markdown('<p class="section-title">Extensões de Anúncio</p>', unsafe_allow_html=True)
            st.markdown("**Sitelinks**")
            cols = st.columns(4)
            for i, sl in enumerate(ext["sitelinks"][:4]):
                with cols[i % 4]:
                    st.markdown(f"""
                    <div class="ad-card">
                        <strong>{sl['titulo']}</strong><br>
                        <small>{sl['descricao1']}</small><br>
                        <small>{sl['descricao2']}</small><br>
                        <code style="font-size:0.75rem">{sl['url_path']}</code>
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown("**Callouts**")
            st.markdown(" ".join([f'<span class="callout-tag">{c}</span>' for c in ext["callouts"]]), unsafe_allow_html=True)
            st.markdown(f"**Snippet · {ext['snippet_cabecalho']}**")
            st.markdown(" ".join([f'<span class="callout-tag">{v}</span>' for v in ext["snippet_valores"]]), unsafe_allow_html=True)

        neg = resultado.get("keywords_negativas")
        if neg:
            st.markdown('<p class="section-title">Palavras-chave Negativas</p>', unsafe_allow_html=True)
            st.markdown(" ".join([f'<span class="neg-tag">{k}</span>' for k in neg["keywords"]]), unsafe_allow_html=True)

    st.markdown('<p class="section-title">Exportar</p>', unsafe_allow_html=True)
    col_txt, col_csv = st.columns(2)
    slug = (cliente or "export").replace(" ", "_")
    with col_txt:
        st.download_button(
            "Baixar como .txt",
            data=build_txt_export(all_resultados, cliente),
            file_name=f"anuncios_{slug}.txt",
            mime="text/plain",
            key=f"dl_txt_{entry_id or 'live'}",
        )
    with col_csv:
        st.download_button(
            "Baixar para Google Ads Editor (.csv)",
            data=build_csv_export(all_resultados, cliente, lp_url),
            file_name=f"ads_editor_{slug}.csv",
            mime="text/csv",
            key=f"dl_csv_{entry_id or 'live'}",
        )

# ─── PAGE CONFIG + CSS ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Dutra Tráfego", page_icon="▲", layout="wide")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
    body, .main, .stApp, p, div, label, input, textarea, button,
    h1, h2, h3, h4, h5, h6, a, li, td, th {
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .stApp, .main, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #ffffff !important;
    }
    [data-testid="stSidebar"], [data-testid="stHeader"] {
        background-color: #ffffff !important;
    }
    section[data-testid="stMain"] > div {
        background-color: #ffffff !important;
    }
    .main-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #0a0a0a;
        letter-spacing: -0.04em;
        margin-bottom: 0;
        line-height: 1;
    }
    .main-title span { color: #2563eb; }
    .subtitle {
        color: #9ca3af;
        font-size: 0.82rem;
        font-weight: 400;
        margin-top: 0.4rem;
        margin-bottom: 2.5rem;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    .section-title {
        font-size: 0.72rem;
        font-weight: 600;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin: 2rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #f3f4f6;
    }
    .ad-card {
        background: #fafafa;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border: 1px solid #e5e7eb;
    }
    .char-ok   { color: #16a34a; font-weight: 500; font-size: 0.75rem; }
    .char-warn { color: #dc2626; font-weight: 500; font-size: 0.75rem; }
    .neg-tag {
        display: inline-block;
        background: #fff1f2;
        color: #be123c;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 3px;
        margin: 3px 2px;
    }
    .callout-tag {
        display: inline-block;
        background: #f0fdf4;
        color: #15803d;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 3px;
        margin: 3px 2px;
    }
    div[data-testid="stForm"] { background: transparent; }
    .stButton > button {
        background: #0a0a0a;
        color: #ffffff;
        border: none;
        border-radius: 4px;
        padding: 0.6rem 2rem;
        font-size: 0.88rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        transition: background 0.15s;
    }
    .stButton > button:hover { background: #2563eb; }
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stNumberInput > div > div > input {
        border-radius: 4px !important;
        border: 1px solid #e5e7eb !important;
        font-size: 0.88rem !important;
    }
    .stExpander { border: 1px solid #f3f4f6 !important; border-radius: 4px !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #f3f4f6; }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.82rem;
        font-weight: 500;
        color: #6b7280;
        padding: 0.5rem 1.2rem;
        border: none;
        background: transparent;
    }
    .stTabs [aria-selected="true"] { color: #0a0a0a; border-bottom: 2px solid #0a0a0a; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">Dutra <span>Tráfego</span></p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Gerador de Anúncios · Google Ads · Metodologia Gianini</p>', unsafe_allow_html=True)

if not os.getenv("ANTHROPIC_API_KEY") or not os.getenv("TAVILY_API_KEY"):
    st.error("Chaves de API não encontradas. Configure ANTHROPIC_API_KEY e TAVILY_API_KEY no arquivo `.env`.")
    st.stop()

# ─── TABS ─────────────────────────────────────────────────────────────────────────
tab_gerar, tab_historico = st.tabs(["Gerar", "Histórico"])

# ═══════════════════════════════════════════════════════════════════════════════════
#  TAB GERAR
# ═══════════════════════════════════════════════════════════════════════════════════
with tab_gerar:

    # ── Seletor de cliente ──
    clients      = load_clients()
    client_names = ["Novo cliente"] + [c["nome"] for c in clients]
    selected_name = st.selectbox("", client_names, label_visibility="collapsed")

    selected_client = None
    if selected_name != "Novo cliente":
        selected_client = next((c for c in clients if c["nome"] == selected_name), None)

    def val(field, default=""):
        return selected_client.get(field, default) if selected_client else default

    # ── Upload de métricas (fora do form para processar imediatamente) ──
    st.markdown('<p class="section-title">Importar anúncios com métricas</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "",
        type=["csv", "xlsx", "xls"],
        label_visibility="collapsed",
        help="Suba um relatório do Google Ads ou o CSV exportado por esta ferramenta.",
        key="ads_upload",
    )

    if uploaded_file is not None:
        texto_parsed, df_preview, erro = parse_ads_file(uploaded_file)
        if erro:
            st.error(f"Erro ao ler o arquivo: {erro}")
            st.session_state.pop("parsed_ads_text", None)
            st.session_state.pop("parsed_ads_df", None)
        elif texto_parsed:
            st.session_state["parsed_ads_text"] = texto_parsed
            st.session_state["parsed_ads_df"]   = df_preview
            n = len(df_preview.dropna(how="all"))
            st.success(f"{n} linha(s) importada(s). Os dados foram carregados no campo de anúncios abaixo.")
    else:
        # Limpa ao remover o arquivo
        st.session_state.pop("parsed_ads_text", None)
        st.session_state.pop("parsed_ads_df", None)

    if "parsed_ads_df" in st.session_state:
        with st.expander("Preview do arquivo importado", expanded=False):
            st.dataframe(st.session_state["parsed_ads_df"], use_container_width=True)

    # ── Formulário ──
    with st.form("form_anuncios"):
        col1, col2 = st.columns(2)

        with col1:
            cliente = st.text_input(
                "Nome do cliente / projeto",
                value=val("nome"),
                placeholder="Ex: Clínica Dra. Ana",
            )
            produto = st.text_area(
                "O que o negócio vende?",
                value=val("produto"),
                placeholder="Descreva o produto/serviço, público-alvo, diferenciais...",
                height=120,
            )
            nao_vende = st.text_input(
                "O que NÃO vende?",
                value=val("nao_vende"),
                placeholder="Ex: Não vendemos plano mensal, apenas pacotes avulsos",
            )

        with col2:
            lp_url = st.text_input(
                "URL da landing page (opcional)",
                value=val("lp_url"),
                placeholder="https://seusite.com.br/pagina",
            )
            palavra_chave = st.text_input(
                "Palavra-chave principal (opcional)",
                value=val("palavra_chave"),
                placeholder="Ex: curso de google ads",
                help="O agente pesquisa essa keyword na SERP e analisa os concorrentes.",
            )
            qtd = st.number_input(
                "Quantas ideias por grupo?",
                min_value=1, max_value=10, value=3, step=1,
            )

        grupos_texto = st.text_area(
            "Grupos de anúncio (opcional) — um por linha",
            value=val("grupos"),
            placeholder="Ex:\nClareamento Dental\nAparelho Invisível\nConsulta Gratuita",
            height=80,
            help="Se preenchido, o agente gera anúncios separados para cada grupo.",
        )

        # Usa texto importado se disponível, senão perfil salvo
        anuncios_default = st.session_state.get("parsed_ads_text", val("anuncios_atuais"))

        anuncios_atuais = st.text_area(
            "Seus anúncios atuais (opcional) — cole ou importe com métricas acima",
            value=anuncios_default,
            placeholder="Ex:\nTítulos: Curso Google Ads Online | Aprenda em 30 Dias\nDescrições: Método passo a passo...\nCTR: 1.2%, Conv.: 3%",
            height=100,
        )

        col_sub, col_save = st.columns([3, 1])
        with col_sub:
            submitted = st.form_submit_button("Gerar Anúncios")
        with col_save:
            save_profile = st.form_submit_button("Salvar perfil")

    # ── Salvar perfil ──
    if save_profile:
        if not cliente.strip():
            st.warning("Preencha o nome do cliente para salvar.")
        else:
            clients  = load_clients()
            existing = next((c for c in clients if c["nome"] == cliente.strip()), None)
            profile  = {
                "id":             existing["id"] if existing else str(uuid.uuid4()),
                "nome":           cliente.strip(),
                "produto":        produto.strip(),
                "nao_vende":      nao_vende.strip(),
                "lp_url":         lp_url.strip(),
                "palavra_chave":  palavra_chave.strip(),
                "grupos":         grupos_texto.strip(),
                "anuncios_atuais": anuncios_atuais.strip(),
                "updated_at":     datetime.now().strftime("%Y-%m-%d"),
            }
            if existing:
                clients = [profile if c["nome"] == cliente.strip() else c for c in clients]
                st.success(f"Perfil de '{cliente.strip()}' atualizado.")
            else:
                clients.append(profile)
                st.success(f"Perfil de '{cliente.strip()}' salvo.")
            save_clients(clients)
            st.rerun()

    # ── Execução ──
    if submitted:
        if not produto.strip():
            st.warning("Preencha o campo 'O que o negócio vende'.")
            st.stop()

        grupos = [g.strip() for g in grupos_texto.strip().splitlines() if g.strip()]
        runs   = grupos if grupos else [""]

        all_resultados = []

        status = st.status("Gerando anúncios...", expanded=True)
        with status:
            for i, grupo in enumerate(runs):
                label = f"Grupo {i+1}/{len(runs)}: {grupo}..." if grupo else "Pesquisando persona e concorrentes..."
                st.write(label)

                produto_input = produto.strip()
                if grupo:
                    produto_input += f"\n\nGRUPO DE ANÚNCIO ESPECÍFICO: {grupo}"

                try:
                    resultado_raw  = workflow.invoke({
                        "produto_vende":     produto_input,
                        "produto_nao_vende": nao_vende.strip(),
                        "quantidade_ideias": int(qtd),
                        "landing_page_url":  lp_url.strip(),
                        "palavra_chave":     palavra_chave.strip(),
                        "anuncios_atuais":   anuncios_atuais.strip(),
                        "erros_validacao":   "",
                        "erros_politica":    "",
                        "tentativas":        0,
                    })
                    resultado_dict = serialize_resultado(resultado_raw)
                    all_resultados.append({"grupo": grupo, "resultado": resultado_dict})
                    st.write(f"Concluído{' — ' + grupo if grupo else ''}.")
                except Exception as e:
                    st.error(f"Erro ao executar o agente: {e}")
                    st.stop()

        status.update(label="Anúncios gerados.", state="complete")

        # Salva no histórico
        history = load_history()
        entry   = {
            "id":           str(uuid.uuid4()),
            "cliente":      cliente.strip() or "—",
            "data":         datetime.now().strftime("%Y-%m-%d %H:%M"),
            "inputs": {
                "produto":        produto.strip(),
                "nao_vende":      nao_vende.strip(),
                "lp_url":         lp_url.strip(),
                "palavra_chave":  palavra_chave.strip(),
                "qtd":            int(qtd),
                "grupos":         grupos,
            },
            "resultados":   all_resultados,
            "observacoes":  "",
        }
        history.insert(0, entry)
        save_history(history)

        st.session_state["last_resultados"] = all_resultados
        st.session_state["last_cliente"]    = cliente.strip()
        st.session_state["last_lp_url"]     = lp_url.strip()

    # Renderiza resultado da última geração
    if "last_resultados" in st.session_state:
        render_results(
            st.session_state["last_resultados"],
            st.session_state.get("last_cliente", ""),
            st.session_state.get("last_lp_url", ""),
        )

# ═══════════════════════════════════════════════════════════════════════════════════
#  TAB HISTÓRICO
# ═══════════════════════════════════════════════════════════════════════════════════
with tab_historico:

    history = load_history()

    if not history:
        st.markdown('<p style="color:#9ca3af;font-size:0.88rem;margin-top:1rem;">Nenhuma geração salva ainda.</p>', unsafe_allow_html=True)
    else:
        for entry in history:
            grupos_info = ""
            if entry["inputs"].get("grupos"):
                grupos_info = "  ·  " + "  /  ".join(entry["inputs"]["grupos"])

            col_exp, col_del = st.columns([12, 1])
            with col_del:
                if st.button("✕", key=f"del_{entry['id']}"):
                    history_up = [h for h in load_history() if h["id"] != entry["id"]]
                    save_history(history_up)
                    st.rerun()
            with col_exp:
                label = f"**{entry['cliente']}** · {entry['data']}{grupos_info}"
                with st.expander(label, expanded=False):

                    # Observações
                    obs_key = f"obs_{entry['id']}"
                    obs_val = st.text_area(
                        "Observações",
                        value=entry.get("observacoes", ""),
                        key=obs_key,
                        height=68,
                        placeholder="Ex: cliente aprovou ideia 2, pausar em agosto...",
                    )
                    if st.button("Salvar observação", key=f"save_obs_{entry['id']}"):
                        history_up = load_history()
                        for h in history_up:
                            if h["id"] == entry["id"]:
                                h["observacoes"] = obs_val
                        save_history(history_up)
                        st.success("Observação salva.")

                    st.divider()

                    render_results(
                        entry["resultados"],
                        entry["cliente"],
                        entry["inputs"].get("lp_url", ""),
                        entry_id=entry["id"],
                    )
