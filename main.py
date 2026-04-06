import os
import re
from typing import TypedDict, List, Optional

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from tavily import TavilyClient
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.table import Table
from rich import box

load_dotenv()

# --- Configurações --- #
MAX_RETRIES = 3
MODEL_NAME  = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))

# ─────────────────────────────────────────
#  MODELOS PYDANTIC
# ─────────────────────────────────────────
class IdeiaAnuncio(BaseModel):
    foco: str      = Field(description="Gatilho principal (Dor, Objeção, Branding, CTA, Conquista de Concorrente).")
    intencao: str  = Field(description="Estágio do funil: 'Fundo de Funil', 'Meio de Funil' ou 'Conquista de Concorrente'.")
    titulos: List[str]   = Field(description="Exatamente 6 títulos, cada um com NO MÁXIMO 30 caracteres.")
    descricoes: List[str] = Field(description="Exatamente 6 descrições, cada uma entre 60 e 90 caracteres.")

class ListaIdeias(BaseModel):
    ideias: List[IdeiaAnuncio]

class Sitelink(BaseModel):
    titulo:     str = Field(description="Título do sitelink (máx 25 chars).")
    descricao1: str = Field(description="Linha 1 da descrição (máx 35 chars).")
    descricao2: str = Field(description="Linha 2 da descrição (máx 35 chars).")
    url_path:   str = Field(description="Sugestão de caminho de URL (ex: /preco, /depoimentos).")

class Extensoes(BaseModel):
    sitelinks:          List[Sitelink] = Field(description="Exatamente 4 sitelinks.")
    callouts:           List[str]      = Field(description="4 a 6 frases de destaque (callouts), máx 25 chars cada.")
    snippet_cabecalho:  str            = Field(description="Cabeçalho do snippet estruturado (ex: Serviços, Tipos, Modelos).")
    snippet_valores:    List[str]      = Field(description="4 a 8 valores para o snippet estruturado.")

class KeywordsNegativas(BaseModel):
    keywords: List[str] = Field(description="Lista de palavras-chave negativas recomendadas.")

# ─────────────────────────────────────────
#  ESTADO GLOBAL
# ─────────────────────────────────────────
class State(TypedDict):
    # Inputs do usuário
    produto_vende:          str
    produto_nao_vende:      str
    quantidade_ideias:      int
    landing_page_url:       str
    palavra_chave:          str   # palavra-chave principal para análise SERP
    anuncios_atuais:        str   # anúncios já rodando com métricas (opcional)
    # Dados gerados pelos nós
    persona_doc:            str
    concorrencia_insights:  str
    landing_page_content:   str
    analise_competitiva:    str   # relatório do novo nó de inteligência
    anuncios_gerados:       ListaIdeias
    extensoes:              Extensoes
    keywords_negativas:     KeywordsNegativas
    # Controle de fluxo
    erros_validacao: str
    erros_politica:  str
    tentativas:      int

# ─────────────────────────────────────────
#  CLIENTES GLOBAIS
# ─────────────────────────────────────────
llm            = ChatAnthropic(model=MODEL_NAME, temperature=TEMPERATURE)
llm_ideias     = llm.with_structured_output(ListaIdeias)
llm_extensoes  = llm.with_structured_output(Extensoes)
llm_negativas  = llm.with_structured_output(KeywordsNegativas)

try:
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
except Exception as e:
    print(f"[Aviso] Tavily indisponível: {e}")
    tavily_client = None

# ─────────────────────────────────────────
#  NÓ 1 — PESQUISADOR & ESTRATEGISTA
# ─────────────────────────────────────────
def pesquisar_estrategia(state: State) -> dict:
    print("[Estrategista] Iniciando pesquisa de persona e concorrentes...")
    produto    = state["produto_vende"]
    nao_vende  = state["produto_nao_vende"]
    lp_url     = state.get("landing_page_url", "").strip()

    # ── Pesquisa de concorrentes ──
    insights_concorrencia = "Insights indisponíveis."
    if tavily_client:
        try:
            resultado = tavily_client.search(
                query=f"anúncios patrocinados Google Ads para {produto}",
                search_depth="advanced",
                max_results=5,
            )
            snippets = [r["content"] for r in resultado.get("results", [])]
            insights_concorrencia = " ".join(snippets)
        except Exception as e:
            insights_concorrencia = f"Erro na pesquisa: {e}"

    # ── Leitura da landing page ──
    landing_content = ""
    if lp_url and tavily_client:
        try:
            extract = tavily_client.extract(urls=[lp_url])
            pages   = extract.get("results", [])
            if pages:
                landing_content = pages[0].get("raw_content", "")[:3000]
            print(f"[Estrategista] Landing page lida: {lp_url}")
        except Exception as e:
            print(f"[Estrategista] Não foi possível ler a landing page: {e}")

    # ── Documento de Persona (Metodologia Gianini Completa) ──
    contexto_lp = f"\nConteúdo da landing page (use para alinhar copy):\n{landing_content}" if landing_content else ""
    prompt_persona = f"""
    Você é um estrategista sênior de Google Ads seguindo exatamente a metodologia de Adriano Gianini
    do curso Máquina de Tráfego e Conversão.

    Produto/serviço: {produto}
    O que NÃO vende / público que NÃO quer atrair: {nao_vende}
    {contexto_lp}

    Crie um Documento de Persona completo cobrindo TODOS os pontos abaixo.
    Lembre-se: as informações devem ser importantes para o CLIENTE, não para o vendedor.

    1. PROBLEMA QUE RESOLVE
       - Qual dor, problema ou sofrimento concreto esse produto/serviço elimina?

    2. COMO A PERSONA PESQUISA
       - Quais termos ela digita no Google ao buscar uma solução?
       - Quais variações de busca são mais prováveis?

    3. DORES, PROBLEMAS E SOFRIMENTOS
       - Liste as principais dores (o que tira o sono, o que frustra, o que ela quer eliminar).

    4. DESEJOS, SONHOS E OBJETIVOS
       - O que ela quer conquistar, sentir ou realizar ao comprar?

    5. OBJEÇÕES
       - Simples (preço, parcelamento, prazo, localização) — podem aparecer no anúncio.
       - Complexas (confiança, medo de não funcionar) — para a landing page.

    6. O QUE ELA VALORIZA / DIFERENCIAL REAL
       - O que é importante PARA ELA ao escolher um fornecedor?
       - O que a faria escolher você em vez do concorrente?

    7. O QUE ELA ODEIA / O QUE A FARIA NÃO COMPRAR
       - O que afastaria definitivamente essa pessoa?

    8. NÍVEL DE CONSCIÊNCIA / ETAPA DA JORNADA
       - Ela está em: Aprendizado (não sabe que tem problema) | Reconhecimento (sabe o problema) |
         Consideração (busca solução) | Decisão (escolhe fornecedor)?
       - Qual etapa é mais comum para esse produto/serviço?

    9. CONCORRENTES DIRETOS
       - Quem oferece a mesma solução?

    10. CONCORRENTES POR SOLUÇÃO
        - Quem resolve o mesmo problema de forma diferente? (ex: academia vs. app de treino)

    11. TERMOS DE PESQUISA INTERESSANTES
        - Palavras-chave que indicam intenção de compra real.

    12. TERMOS RUINS / PÚBLICO SUJO
        - Buscas que atraem pessoas que NÃO vão comprar (ex: "grátis", "como fazer sozinho").

    13. COPIES INTERESSANTES
        - 3 a 5 ângulos de copy que têm potencial alto de conversão para esse produto.

    Seja analítico, direto e focado em performance de anúncios pagos.
    """
    resposta = llm.invoke([
        SystemMessage(content="Você é especialista em estratégia de Google Ads e análise de personas seguindo a metodologia Adriano Gianini."),
        HumanMessage(content=prompt_persona),
    ])

    return {
        "persona_doc":           resposta.content,
        "concorrencia_insights": insights_concorrencia,
        "landing_page_content":  landing_content,
        "tentativas":            0,
    }

# ─────────────────────────────────────────
#  NÓ 2 — INTELIGÊNCIA COMPETITIVA
# ─────────────────────────────────────────
def analisar_concorrencia(state: State) -> dict:
    palavra_chave   = state.get("palavra_chave", "").strip()
    anuncios_atuais = state.get("anuncios_atuais", "").strip()
    produto         = state["produto_vende"]

    if not palavra_chave and not anuncios_atuais:
        return {"analise_competitiva": ""}

    print("[Inteligência Competitiva] Analisando SERP e anúncios existentes...")

    # ── Coleta de dados da SERP ──
    serp_raw = ""
    if palavra_chave and tavily_client:
        try:
            # Busca 1: keyword principal — títulos de página espelham títulos de anúncio
            r1 = tavily_client.search(
                query=palavra_chave,
                search_depth="advanced",
                max_results=7,
                include_answer=False,
            )
            snippets = []
            for res in r1.get("results", []):
                titulo  = res.get("title", "")
                content = res.get("content", "")[:400]
                url     = res.get("url", "")
                snippets.append(
                    f"[TÍTULO DO CONCORRENTE] {titulo}\n"
                    f"URL: {url}\n"
                    f"Trecho da página: {content}"
                )
            serp_raw = "\n\n---\n\n".join(snippets)

            # Busca 2: variante transacional — atrai mais resultados com intenção de compra
            r2 = tavily_client.search(
                query=f"comprar {palavra_chave} preço",
                search_depth="advanced",
                max_results=5,
                include_answer=False,
            )
            snippets2 = []
            for res in r2.get("results", []):
                titulo  = res.get("title", "")
                content = res.get("content", "")[:300]
                url     = res.get("url", "")
                snippets2.append(
                    f"[TÍTULO DO CONCORRENTE] {titulo}\n"
                    f"URL: {url}\n"
                    f"Trecho: {content}"
                )
            if snippets2:
                serp_raw += "\n\n--- BUSCA TRANSACIONAL (intenção de compra) ---\n\n" + "\n\n---\n\n".join(snippets2)

            # Busca 3: análise de anúncios — busca original mantida
            r3 = tavily_client.search(
                query=f"anúncios google ads {palavra_chave} concorrentes",
                search_depth="basic",
                max_results=5,
            )
            extras = [res.get("content", "")[:300] for res in r3.get("results", [])]
            if extras:
                serp_raw += "\n\n--- BUSCA DE ANÚNCIOS ---\n\n" + "\n".join(extras)

        except Exception as e:
            serp_raw = f"Erro ao buscar SERP: {e}"

    # ── Análise pelo LLM ──
    secao_serp = f"""
DADOS DA SERP PARA A PALAVRA-CHAVE: "{palavra_chave}"
{serp_raw if serp_raw else "Sem dados de SERP (palavra-chave não informada ou Tavily indisponível)."}
""" if palavra_chave else ""

    secao_proprios = f"""
ANÚNCIOS ATUAIS DO CLIENTE (com métricas de performance):
{anuncios_atuais}
""" if anuncios_atuais else ""

    prompt = f"""
Você é um analista sênior de Google Ads, especialista em inteligência competitiva.
Produto/serviço analisado: {produto}

{secao_serp}
{secao_proprios}

Produza um RELATÓRIO DE INTELIGÊNCIA COMPETITIVA cobrindo:

1. PADRÕES DA CONCORRÊNCIA NA SERP
   - Liste os títulos reais dos concorrentes encontrados (campo [TÍTULO DO CONCORRENTE]).
   - Quais ângulos de copy estão usando? Quais promessas, gatilhos e CTAs aparecem mais?
   - O que NINGUÉM está dizendo? (gap de oportunidade)

2. ANÁLISE DOS ANÚNCIOS ATUAIS DO CLIENTE
   (preencha apenas se houver anúncios atuais fornecidos)
   - Quais títulos/descrições estão com performance fraca? Por quê?
   - Quais têm potencial mas precisam de ajuste?
   - O que está faltando em relação ao que os concorrentes fazem melhor?

3. RECOMENDAÇÕES ESTRATÉGICAS
   - Top 3 ângulos de copy que o cliente deveria testar com base na análise.
   - Top 3 diferenças que podem ser exploradas como vantagem competitiva.
   - Sugestão de foco para os novos anúncios (dor, desejo, objeção, conquista?).

Seja direto, analítico e orientado a performance. Esse relatório será usado pelo
Copywriter para criar anúncios superiores aos da concorrência.
"""

    try:
        resposta = llm.invoke([
            SystemMessage(content="Você é analista sênior de Google Ads especialista em inteligência competitiva e copy persuasivo."),
            HumanMessage(content=prompt),
        ])
        analise = resposta.content
    except Exception as e:
        analise = f"Erro na análise competitiva: {e}"

    print("[Inteligência Competitiva] Relatório gerado.")
    return {"analise_competitiva": analise}

# ─────────────────────────────────────────
#  NÓ 3 — COPYWRITER
# ─────────────────────────────────────────
def gerar_copy(state: State) -> dict:
    tentativas = state.get("tentativas", 0) + 1
    print(f"[Copywriter] Gerando anúncios... (tentativa {tentativas}/{MAX_RETRIES})")

    produto    = state["produto_vende"]
    qtd        = state["quantidade_ideias"]
    persona    = state["persona_doc"]
    insights   = state["concorrencia_insights"]
    analise    = state.get("analise_competitiva", "")
    erros      = state.get("erros_validacao", "") + state.get("erros_politica", "")

    secao_analise = (
        "RELATÓRIO DE INTELIGÊNCIA COMPETITIVA (análise aprofundada da SERP + anúncios atuais):\n" + analise
    ) if analise else ""

    instrucoes_correcao = ""
    if erros:
        instrucoes_correcao = f"""
        ⚠️ TENTATIVA ANTERIOR REJEITADA — CORRIJA ESTES ERROS:
        {erros}

        Relembre as regras:
        - Títulos: MÁXIMO 30 caracteres (incluindo espaços)
        - Descrições: ENTRE 55 E 90 caracteres (incluindo espaços)
        - Sem superlativos (melhor, nº 1, líder) sem comprovação
        - Sem pontuação excessiva (!!! ou ???)
        - Sem palavras totalmente em MAIÚSCULAS
        """

    prompt = f"""
    Você é um Copywriter Especialista em Google Ads, seguindo a metodologia Adriano Gianini
    do curso Máquina de Tráfego e Conversão.

    Produto: {produto}
    Objetivo: criar {qtd} ideias de anúncios.

    DOCUMENTO DE PERSONA (use TUDO isso para criar os anúncios):
    {persona}

    INSIGHTS DE CONCORRENTES (pesquisa geral):
    {insights}

    {secao_analise}

    ═══════════════════════════════════════════
    PRINCÍPIOS GIANINI PARA CRIAÇÃO DE ANÚNCIOS
    ═══════════════════════════════════════════

    1. MISSÃO DO ANÚNCIO
       - Missão 1: capturar a atenção da persona imediatamente.
       - Missão 2: filtrar o público — o anúncio deve falar com a pessoa certa
         (ex: "Para você que é empresário...", "Você que busca X...").
       - O anúncio deve fazer a persona pensar: "Esse anúncio foi feito pra mim."

    2. ANÚNCIO = SEQUÊNCIA DE GATILHOS
       - Cada ideia de anúncio é um gatilho central (dor, desejo, objeção, conquista de concorrente).
       - Os títulos devem seguir uma sequência lógica: Problema → Solução → Diferencial ou CTA.
       - Priorize a DOR e o DESEJO da persona — não os benefícios que VOCÊ acha importantes.

    3. PALAVRA-CHAVE NO TÍTULO
       - O termo principal de busca deve aparecer, de preferência, no primeiro ou segundo título.
       - Pessoas leem da esquerda para direita — a palavra-chave no início aumenta o CTR e o Índice de Qualidade.

    4. COPY SEGMENTADA
       - Quando relevante, use copy que identifica a persona: "Para autônomos", "Ideal para pequenas empresas", etc.
       - Isso filtra o público e aumenta a taxa de cliques qualificados.

    5. ABORDAR OBJEÇÕES SIMPLES NOS TÍTULOS/DESCRIÇÕES
       - Parcelamento, prazo, localização, atendimento, garantia — quando aplicável.
       - Objeções simples podem e devem aparecer no anúncio.

    6. JORNADA DE COMPRA → INTENÇÃO
       - "Fundo de Funil": persona na decisão de compra, busca direta pelo produto/serviço.
       - "Meio de Funil": persona considera soluções, compara opções.
       - "Conquista de Concorrente": persona busca o concorrente pelo nome ou categoria.

    ═══════════════════════════════════════════
    REGRAS TÉCNICAS OBRIGATÓRIAS
    ═══════════════════════════════════════════
    T1. Cada ideia: EXATAMENTE 6 títulos + 6 descrições.
    T2. Títulos: NO MÁXIMO 30 caracteres (incluindo espaços).
    T3. Descrições: ENTRE 55 E 90 caracteres (incluindo espaços).
    T4. Campo "intencao": "Fundo de Funil", "Meio de Funil" ou "Conquista de Concorrente".

    REGRAS DE POLÍTICA DO GOOGLE ADS:
    T5. Proibido superlativos sem prova: "melhor", "nº 1", "número 1", "líder", "superior".
    T6. Máximo 1 ponto de exclamação por peça. Proibido "!!" ou "??".
    T7. Proibido palavras inteiras em MAIÚSCULAS (exceto siglas de até 3 letras).
    {instrucoes_correcao}
    """

    try:
        ideias = llm_ideias.invoke([
            SystemMessage(content="Você é copywriter de Google Ads. Siga RIGOROSAMENTE todas as regras técnicas e de política."),
            HumanMessage(content=prompt),
        ])
    except Exception as e:
        print(f"[Copywriter] Erro ao gerar saída estruturada: {e}. Tentando novamente...")
        return {
            "tentativas": tentativas,
            "erros_validacao": f"Erro de formato na tentativa {tentativas}: {str(e)[:200]}. Gere novamente.",
            "erros_politica": "",
        }

    return {"anuncios_gerados": ideias, "tentativas": tentativas}

# ─────────────────────────────────────────
#  NÓ 3 — VALIDADOR (CARACTERES + POLÍTICA)
# ─────────────────────────────────────────
SUPERLATIVOS   = ["melhor", "nº 1", "número 1", "n° 1", "líder", "superior", "número um"]
CAPS_SIGLAS_OK = re.compile(r'^[A-Z]{1,3}$')

def validar_regras(state: State) -> dict:
    print("[Validador] Verificando caracteres e política...")
    ideias_obj = state.get("anuncios_gerados")

    if not ideias_obj or not ideias_obj.ideias:
        return {"erros_validacao": "Nenhuma ideia foi gerada.", "erros_politica": ""}

    erros_chars    = []
    erros_politica = []

    for idx, ideia in enumerate(ideias_obj.ideias):
        n = idx + 1

        # Contagem de peças
        if len(ideia.titulos) != 6:
            erros_chars.append(f"Ideia {n}: gerou {len(ideia.titulos)} títulos, precisa de 6.")
        if len(ideia.descricoes) != 6:
            erros_chars.append(f"Ideia {n}: gerou {len(ideia.descricoes)} descrições, precisa de 6.")

        # Títulos — caracteres
        for i, t in enumerate(ideia.titulos):
            if len(t) > 30:
                erros_chars.append(f"Ideia {n} › Título {i+1} ({len(t)} chars, limite 30): '{t}'")

        # Descrições — caracteres
        for i, d in enumerate(ideia.descricoes):
            if len(d) > 90:
                erros_chars.append(f"Ideia {n} › Descrição {i+1} ({len(d)} chars, limite 90): '{d}'")
            elif len(d) < 55:
                erros_chars.append(f"Ideia {n} › Descrição {i+1} ({len(d)} chars, mín. 55): '{d}'")

        # Política — todas as peças
        todos = ideia.titulos + ideia.descricoes
        for i, texto in enumerate(todos):
            tipo  = "Título" if i < 6 else "Descrição"
            num   = i + 1 if i < 6 else i - 5

            # Superlativos
            texto_lower = texto.lower()
            for s in SUPERLATIVOS:
                if s in texto_lower:
                    erros_politica.append(f"Ideia {n} › {tipo} {num}: superlativo proibido '{s}' em '{texto}'")

            # Pontuação excessiva
            if "!!" in texto or "??" in texto:
                erros_politica.append(f"Ideia {n} › {tipo} {num}: pontuação excessiva em '{texto}'")

            # MAIÚSCULAS (ignora siglas ≤ 3 letras)
            palavras_caps = [p for p in texto.split() if p.isupper() and not CAPS_SIGLAS_OK.match(p)]
            if palavras_caps:
                erros_politica.append(f"Ideia {n} › {tipo} {num}: palavras em CAPS '{', '.join(palavras_caps)}' em '{texto}'")

    if erros_chars:
        print(f"[Validador] {len(erros_chars)} erro(s) de caracteres. Reenviando ao Copywriter.")
        return {
            "erros_validacao": "\n".join(erros_chars),
            "erros_politica":  "\n".join(erros_politica),
        }

    if erros_politica:
        print(f"[Validador] {len(erros_politica)} violação(ões) de política. Reenviando ao Copywriter.")
        return {
            "erros_validacao": "",
            "erros_politica":  "\n".join(erros_politica),
        }

    print("[Validador] Aprovado! Caracteres e política OK.")
    return {"erros_validacao": "", "erros_politica": ""}

# ─────────────────────────────────────────
#  NÓ 4 — EXTENSÕES DE ANÚNCIO
# ─────────────────────────────────────────
def gerar_extensoes(state: State) -> dict:
    print("[Extensões] Gerando sitelinks, callouts e snippets...")
    produto  = state["produto_vende"]
    persona  = state["persona_doc"]
    lp_url   = state.get("landing_page_url", "")

    ref_lp = f"A URL base do site é: {lp_url}" if lp_url else ""

    prompt = f"""
    Você é especialista em extensões de Google Ads, seguindo a metodologia Adriano Gianini.
    Produto: {produto}
    {ref_lp}

    Documento de persona:
    {persona}

    Gere extensões de anúncio com foco em QUEBRAR OBJEÇÕES SIMPLES e reforçar diferenciais
    que são importantes PARA O CLIENTE (não para o vendedor).

    SITELINKS (exatamente 4):
    - Título: máx 25 caracteres — use páginas estratégicas (preço, depoimentos, sobre, garantia, etc.)
    - Descrição 1 e 2: máx 35 caracteres cada — reforce o benefício de clicar naquela página
    - URL path: sugestão de caminho (/preco, /depoimentos, /garantia, etc.)

    CALLOUTS (4 a 6 frases de destaque):
    - Máx 25 caracteres cada
    - Foque em objeções simples e diferenciais reais que a persona valoriza
    - Ex: "Sem Taxa de Adesão", "Atendimento em 24h", "Resultado em 30 Dias"
    - Baseie-se nas objeções simples e no que a persona valoriza (do documento acima)

    SNIPPET ESTRUTURADO (1 cabeçalho + 4 a 8 valores):
    - Escolha o cabeçalho mais adequado: Serviços, Tipos, Modelos, Cursos, Planos, etc.
    - Valores devem ser as principais entregas/modalidades do produto
    """

    try:
        extensoes = llm_extensoes.invoke([
            SystemMessage(content="Você é especialista em extensões de Google Ads. Siga rigorosamente os limites de caracteres."),
            HumanMessage(content=prompt),
        ])
    except Exception as e:
        print(f"[Extensões] Erro ao gerar saída estruturada: {e}. Pulando extensões.")
        extensoes = None

    return {"extensoes": extensoes}

# ─────────────────────────────────────────
#  NÓ 5 — PALAVRAS-CHAVE NEGATIVAS
# ─────────────────────────────────────────
def gerar_keywords_negativas(state: State) -> dict:
    print("[Negativas] Gerando lista de palavras-chave negativas...")
    produto   = state["produto_vende"]
    nao_vende = state["produto_nao_vende"]
    persona   = state["persona_doc"]

    prompt = f"""
    Você é especialista em estrutura de campanhas Google Ads, seguindo a metodologia Adriano Gianini.

    Produto: {produto}
    O que NÃO vende / público que NÃO quer atrair: {nao_vende}

    Documento de persona (use os "Termos Ruins / Público Sujo" e "O que ela odeia"):
    {persona}

    Gere uma lista de palavras-chave negativas para eliminar o "público sujo" — pessoas que clicam
    mas nunca vão comprar. Considere:

    1. Termos relacionados ao que NÃO é vendido (direto do campo acima).
    2. Intenções erradas: "grátis", "de graça", "download", "como fazer", "tutorial", "passo a passo",
       "faça você mesmo", "o que é", "significado".
    3. Variações que atraem pesquisadores, não compradores.
    4. Termos que atraem o perfil demográfico errado se aplicável.
    5. Concorrentes pelo nome (se a campanha não for de conquista de concorrente).

    Retorne entre 20 e 35 palavras-chave negativas relevantes para esse produto específico.
    """

    try:
        resultado = llm_negativas.invoke([
            SystemMessage(content="Você é especialista em Google Ads com foco em otimização de budget."),
            HumanMessage(content=prompt),
        ])
    except Exception as e:
        print(f"[Negativas] Erro ao gerar saída estruturada: {e}. Pulando keywords negativas.")
        resultado = None

    return {"keywords_negativas": resultado}

# ─────────────────────────────────────────
#  ROTEADOR
# ─────────────────────────────────────────
def decidir_proximo_passo(state: State) -> str:
    erros_chars    = state.get("erros_validacao", "")
    erros_politica = state.get("erros_politica", "")
    tentativas     = state.get("tentativas", 0)

    tem_erros = bool(erros_chars or erros_politica)

    if not tem_erros:
        return "aprovado"

    if tentativas >= MAX_RETRIES:
        print(f"[Aviso] Limite de {MAX_RETRIES} tentativas. Seguindo com o melhor resultado disponível.")
        return "aprovado"

    return "refazer"

# ─────────────────────────────────────────
#  MONTAGEM DO GRAFO
# ─────────────────────────────────────────
grafo = StateGraph(State)

grafo.add_node("pesquisador",            pesquisar_estrategia)
grafo.add_node("inteligencia",           analisar_concorrencia)
grafo.add_node("copywriter",             gerar_copy)
grafo.add_node("validador",              validar_regras)
grafo.add_node("extensoes",              gerar_extensoes)
grafo.add_node("keywords_negativas",     gerar_keywords_negativas)

grafo.set_entry_point("pesquisador")
grafo.add_edge("pesquisador",        "inteligencia")
grafo.add_edge("inteligencia",       "copywriter")
grafo.add_edge("copywriter",         "validador")
grafo.add_edge("extensoes",          "keywords_negativas")
grafo.add_edge("keywords_negativas", END)

grafo.add_conditional_edges(
    "validador",
    decidir_proximo_passo,
    {"refazer": "copywriter", "aprovado": "extensoes"},
)

app = grafo.compile()

# ─────────────────────────────────────────
#  INTERFACE TERMINAL
# ─────────────────────────────────────────
def _exibir_resultados(console: Console, res: dict) -> None:
    erros_finais = res.get("erros_validacao", "") or res.get("erros_politica", "")
    if erros_finais:
        console.print(f"\n[bold yellow]⚠ Atenção:[/bold yellow] Alguns itens podem ter pendências após {MAX_RETRIES} tentativas.\n")

    console.print("\n[bold green]✅ Anúncios gerados:[/bold green]\n")

    for idx, ideia in enumerate(res["anuncios_gerados"].ideias):
        table = Table(
            title=f"Ideia {idx+1}  |  {ideia.foco}  |  {ideia.intencao}",
            box=box.ROUNDED,
        )
        table.add_column("Tipo",  style="cyan",    no_wrap=True)
        table.add_column("Texto", style="magenta")
        table.add_column("Chars", justify="right")

        for t in ideia.titulos:
            ok = len(t) <= 30
            table.add_row("Título",    t, f"{'[green]' if ok else '[red]'}{len(t)}{'[/green]' if ok else '[/red]'}")
        for d in ideia.descricoes:
            ok = 60 <= len(d) <= 90
            table.add_row("Descrição", d, f"{'[green]' if ok else '[red]'}{len(d)}{'[/green]' if ok else '[/red]'}")

        console.print(table)
        console.print()

    # Extensões
    ext = res.get("extensoes")
    if ext:
        console.print("[bold blue]📎 Extensões de Anúncio:[/bold blue]\n")

        t_sitelinks = Table(title="Sitelinks", box=box.SIMPLE)
        t_sitelinks.add_column("Título",      style="cyan")
        t_sitelinks.add_column("Descrição 1", style="magenta")
        t_sitelinks.add_column("Descrição 2", style="magenta")
        t_sitelinks.add_column("URL Path",    style="dim")
        for sl in ext.sitelinks:
            t_sitelinks.add_row(sl.titulo, sl.descricao1, sl.descricao2, sl.url_path)
        console.print(t_sitelinks)

        console.print(f"\n[cyan]Callouts:[/cyan] {' · '.join(ext.callouts)}")
        console.print(f"[cyan]Snippet [{ext.snippet_cabecalho}]:[/cyan] {' | '.join(ext.snippet_valores)}\n")

    # Keywords negativas
    neg = res.get("keywords_negativas")
    if neg:
        console.print("[bold red]🚫 Palavras-chave negativas sugeridas:[/bold red]")
        console.print("  " + "  ·  ".join(neg.keywords) + "\n")


if __name__ == "__main__":
    console = Console()
    console.print("[bold blue]Agente Autônomo de Google Ads[/bold blue] — Metodologia Adriano Gianini\n")

    if not os.getenv("ANTHROPIC_API_KEY") or not os.getenv("TAVILY_API_KEY"):
        console.print("[bold red]Erro:[/bold red] Configure ANTHROPIC_API_KEY e TAVILY_API_KEY no arquivo .env")
        exit(1)

    vende     = input("O que o seu negócio vende? (detalhe ao máximo): ").strip()
    nao_vende = input("O que o seu negócio NÃO vende? ").strip()
    lp_url    = input("URL da landing page (deixe em branco para pular): ").strip()

    while True:
        try:
            qtd = int(input("Quantas ideias de anúncios você quer? "))
            if qtd > 0:
                break
            print("Digite um número maior que zero.")
        except ValueError:
            print("Entrada inválida. Digite um número inteiro (ex: 3).")

    resultado = app.invoke({
        "produto_vende":     vende,
        "produto_nao_vende": nao_vende,
        "quantidade_ideias": qtd,
        "landing_page_url":  lp_url,
        "erros_validacao":   "",
        "erros_politica":    "",
        "tentativas":        0,
    })

    _exibir_resultados(console, resultado)
