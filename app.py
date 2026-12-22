import os
import re
import requests
import markdown
from datetime import datetime, timedelta
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool

# Load credentials from the .env file
load_dotenv()

# Read the file containing your brand's tone of voice
# Confirme se o nome do arquivo na pasta é "brand_guide.txt" ou "guia_da_marca.txt"
with open("brand_guide.txt", "r", encoding="utf-8") as file:
    brand_guide = file.read()

# Material proprietário da Conclínica (adicione seus dados reais aqui ou leia de um .txt)
conclinica_facts = "Conclínica é um software de gestão para clínicas e consultórios médicos."

# Standard header to avoid Cloudflare blocking on WordPress requests
WP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Configure the AI model (Gemini) and the Google search tool
llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)
search_tool = SerperDevTool()

# --- FETCH ONLY POSTS PUBLISHED OR UPDATED IN THE LAST 12 MONTHS ---
def fetch_existing_wp_posts(limit=50):
    wp_url = os.getenv('WP_URL', '').rstrip('/')
    if not wp_url:
        print("⚠️ WP_URL não configurada no .env.")
        return "No posts found."
        
    api_url = f"{wp_url}/wp-json/wp/v2/posts"
    
    # Calculate the exact date 12 months ago in the format WordPress expects
    cutoff_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%dT%H:%M:%S")
    
    params = {
        "per_page": limit,
        "status": "publish",
        "modified_after": cutoff_date,
        "_fields": "title,link"
    }
    try:
        response = requests.get(api_url, params=params, headers=WP_HEADERS, timeout=20)
        if response.status_code == 200:
            posts = response.json()
            if not posts:
                print("⚠️ No posts published/updated in the last 12 months were found.")
                return "No recent posts found in the last 12 months."
            print(f"✅ {len(posts)} recent Conclínica posts loaded for internal linking.")
            formatted_list = [
                f"- {post['title']['rendered']}: {post['link']}"
                for post in posts
            ]
            return "\n".join(formatted_list)
        print(f"⚠️ Warning: WordPress returned status {response.status_code} when fetching recent posts.")
        return "No posts found."
    except Exception as e:
        print(f"⚠️ Warning: Could not fetch recent posts for internal linking ({e})")
        return "No posts found."

# Define the exact structure of the final output to prevent WordPress errors
class FinalBlogPost(BaseModel):
    title: str = Field(..., description="Engaging, clear main title (H1) optimized for SEO and GEO")
    meta_title: str = Field(..., description="Meta title of up to 60 characters")
    meta_description: str = Field(..., description="Direct meta description of up to 155 characters with main idea and reason to click")
    slug: str = Field(..., description="URL slug: lowercase, no accents, hyphen-separated")
    content: str = Field(..., description="Full article text in Markdown (minimum 1,600 words), without repeating the H1 and WITHOUT divider lines (---)")
    faq: str = Field(..., description="The same FAQ questions and answers as in the article, in plain text")
    sources: list[str] = Field(..., description="All external URLs (studies and official sources) used in the article")

# --- AGENT CREATION ---

researcher = Agent(
    role="Editorial, Scientific Researcher & GEO/Benchmarking Specialist",
    goal="Perform competitor benchmarking, map the sub-questions an AI engine will ask about {topic}, find REAL scientific and official sources, and deliver a detailed, verifiable outline",
    backstory=(
        "Specialist in SEO, GEO (Generative Engine Optimization), and academic research in healthcare and clinic management. Maps what competitors publish to find content gaps (Information Gain) and combines them with scientific and regulatory evidence. Non-negotiable principle: only records a source if its URL appeared in a search or page-read result he actually retrieved. Never completes, reconstructs, or infers URLs, authors, years, or numbers. When nothing is found, writes 'NO STUDY FOUND'."
    ),
    tools=[search_tool],
    llm=llm,
    verbose=True
)

writer = Agent(
    role="Senior Writer Specializing in GEO and Authority Content for Healthcare",
    goal="Write an in-depth article (1,600 to 2,000 words) about {topic} in pt-BR, with self-contained passages that generative search engines can easily cite",
    backstory=f"Experienced healthcare and clinic management writer who masters GEO copywriting. Only uses numbers and claims present in the outline or its sources; with no source, describes the point qualitatively. Strictly follows the brand guidelines below:\n\n{brand_guide}",
    llm=llm,
    verbose=True
)

editor = Agent(
    role="Editor-in-Chief & GEO and Internal Linking Specialist",
    goal="Ensure human-like flow, informational density, natural Conclínica internal links, correct metadata, and complete absence of divider lines and clichés",
    backstory=(
        "Rigorous editor who eliminates AI clichés, preserves the article's depth, weaves internal links organically within paragraphs, and delivers the result in the required structured format. Never fabricates URLs: uses only the ones provided."
    ),
    llm=llm,
    verbose=True
)

# --- TASK CREATION ---

# TASK 1: Benchmarking + Scientific Research + GEO Outline (WITH HUMAN-IN-THE-LOOP PAUSE)
outline_task = Task(
    description="""Topic: '{topic}'.

HONESTY RULE (applies to everything below): only list a study, data point, or URL if it appeared in a search result or page-read result you actually retrieved in this task. Open the page (reading tool) before summarizing a study or a competitor; do not judge by the snippet alone. If nothing relevant is found for a point, write 'NO STUDY FOUND'. Never infer, reconstruct, or 'complete' a URL, authors, year, or numbers.

STEP 1 - INTENT AND QUERY FAN-OUT: search Google for '{topic}' and describe the primary search intent. List 5 to 8 related sub-questions that a generative search engine would likely ask (e.g., how it works, how to implement, cost, risks, legislation/LGPD, comparisons, common mistakes). These must be covered by the H2s and the FAQ.

STEP 2 - BENCHMARKING PER COMPETITOR: run ONE separate search per competitor: 'site:iclinic.com.br/blog {topic}', 'site:feegow.com/blog {topic}', 'site:ninsaude.com {topic}', 'site:amplimed.com.br {topic}', 'site:clinicanasnuvens.com.br {topic}', 'site:gestaods.com.br {topic}'. Open the most relevant article from each and build a table with the columns: competitor | URL | topics covered | what is missing or superficial. If a competitor has no content on the topic, record 'no content found'.

STEP 3 - SCIENTIFIC EVIDENCE: search in Portuguese on SciELO ('site:scielo.br {topic}') and in English on PubMed ('site:pubmed.ncbi.nlm.nih.gov' + the topic's terms translated to English). Select 2 to 4 genuinely relevant studies. For each: title, year, main finding (data, methodology, or conclusion, exactly as stated on the opened page), and the EXACT URL.

STEP 4 - REGULATORY SOURCES: when the topic touches on rules, find the official source (LGPD, CFM, ANS, Ministry of Health) and record the exact URL of the official document.

STEP 5 - PROPRIETARY MATERIAL: use this Conclínica material as the differentiator. Do not invent anything beyond it:
{conclinica_facts}

STEP 6 - OUTLINE for a 1,600 to 2,000-word article with this skeleton:
- Suggested H1 + TL;DR with 3 to 5 bullets (60-80 words)
- 6 H2 sections of ~220-280 words each, written as questions or clear statements, with H3s if useful
- For EACH H2: the question it answers, which study/source goes in (with the URL), and at least 1 original element that does not appear in the benchmarking (example, checklist, framework, or data from the Conclínica material)
- 1 comparison table or summary box (propose columns and rows)
- FAQ with 5 real questions (~50-70 words per answer), derived from the sub-questions in step 1
- Suggested meta title (up to 60 characters) and meta description (up to 155)

END with a section 'DECISIONS FOR YOU TO APPROVE': chosen angle, selected studies, proposed table, and any point where a source was missing.""",
    expected_output="Markdown outline containing: search intent, 5-8 sub-questions, a benchmarking table per competitor, studies and official sources with real URLs, a per-H2 outline with original elements, a proposed table, FAQ, suggested metadata, and the section 'DECISIONS FOR YOU TO APPROVE'.",
    agent=researcher,
    human_input=True  # Pauses for your approval before writing
)

# TASK 2: Deep Copywriting + GEO + Contextualized Scientific Citations
writing_task = Task(
    description="""Write an article in Brazilian Portuguese (pt-BR) about '{topic}', following the approved outline.

STRUCTURE AND LENGTH (word budget):
- TL;DR with 3 to 5 bullets (60-80 words), right at the start. The H1 does NOT go in the text (it goes in a separate field).
- 6 H2 sections of ~220-280 words each (total article: 1,600 to 2,000 words)
- 1 comparison table or summary box in Markdown
- '## Perguntas frequentes' with 5 Q&As (50-70 words each)

ANSWER-FIRST: right below each H2, a 40 to 60 word paragraph that directly answers the section's question. It must be self-contained: name the entity explicitly and do not use 'isso', 'ele', or 'essa prática' to refer to earlier passages.

EVIDENCE:
- Use only numbers, percentages, and claims that are in the outline or in the sources it cites. With no source, describe the point qualitatively; never invent figures.
- Attribute data to its source ('Segundo [fonte, ano], ...').
- Weave each study into the argument (what was observed and why it matters in a clinic's routine), with an inline link [anchor text](URL). Use only URLs present in the outline. Never invent studies, authors, years, or links.
- Each H2 must contain at least 1 original element from this material (example, checklist, framework, or product data) that competitors do not cover:
{conclinica_facts}

STYLE: second person (você), short paragraphs, varied sentence length, concrete clinic and medical office scenarios instead of abstractions. Never use: 'no cenário atual', 'em suma', 'vale ressaltar', 'desbravar', 'crucial', 'nos dias de hoje', 'cada vez mais', 'jornada', 'potencializar', 'um verdadeiro'. Do not repeat 'além disso' as a connector. Follow the brand guide.

DO NOT include internal blog links (the editor will add them).

FORMAT: Markdown only (## H2, ### H3, lists, table, **bold**). Do not use horizontal divider lines (a line containing only ---, *** or ___). The table separator row (|---|---|) is required and allowed. In lists, start each item with a term in **bold**.""",
    expected_output="Complete pt-BR Markdown article, 1,600-2,000 words, with TL;DR, 6 H2s each opening with an answer-first paragraph, a table, a 5-question FAQ, studies woven in with real links, and no divider lines.",
    agent=writer,
    context=[outline_task]
)

# TASK 3: Editing + Natural Internal Linking + Formatting Cleanup
editing_task = Task(
    description="""1. REVIEW: review the article while preserving its full depth and length (it must remain between 1,600 and 2,000 words; do not shorten). Eliminate AI clichés ('no cenário atual', 'em suma', 'vale ressaltar', 'desbravar', 'crucial', 'nos dias de hoje', 'cada vez mais', 'jornada', 'potencializar', 'um verdadeiro'). Vary sentence rhythm and replace abstractions with concrete examples where there is room.

2. NATURAL INTERNAL LINKING (MANDATORY): analyze this list of recent articles from the Conclínica blog:
{existing_posts}
Choose 2 to 4 articles that are genuinely relevant to the topic and insert the links WITHIN sentences and paragraphs, using Markdown [contextual anchor text](URL). Example: 'ao estruturar o [controle financeiro da clínica](URL), o gestor evita...'. Rules:
- descriptive anchor text of 3 to 6 words; never 'clique aqui' or 'saiba mais'
- at most 1 internal link per paragraph, and each URL only once
- no internal links in the TL;DR, the first paragraph, headings, or the FAQ
- only link when the post genuinely complements the passage
- DO NOT create a 'read also' list at the end
- NEVER fabricate URLs: use exclusively the ones in the list above

3. SCIENTIFIC AND GEO VERIFICATION: confirm that the studies are woven into the text with their links intact (do not change or remove external URLs), that the table and FAQ are properly formatted, and that the opening paragraph of each H2 is direct, 40 to 60 words, and self-contained. Do not add new numbers or studies.

4. DIVIDER LINES: remove any line containing only ---, *** or ___. The table separator row (|---|---|) must be kept.

5. STRUCTURED OUTPUT: fill in every field of FinalBlogPost:
- title: the article's H1
- meta_title: up to 60 characters
- meta_description: up to 155 characters, with the main idea and a reason to click
- slug: lowercase, no accents, hyphen-separated
- content: article in Markdown (without the H1)
- faq: the same questions and answers as in the article, in plain text
- sources: all external URLs (studies and official sources) used in the article""",
    expected_output="Completed FinalBlogPost: final article (1,600-2,000 words), 2-4 natural internal links, intact scientific links, no divider lines, with meta_title, meta_description, slug, faq, and sources.",
    agent=editor,
    context=[writing_task],
    output_pydantic=FinalBlogPost
)

# --- FUNCTION TO SAVE TO WORDPRESS ---

def save_to_wordpress(post: FinalBlogPost):
    api_url = f"{os.getenv('WP_URL').rstrip('/')}/wp-json/wp/v2/posts"
    
    # Extra safeguard: remove any divider lines (---, ***, ___) before converting to HTML
    clean_markdown = re.sub(r'^\s*([-*_]){3,}\s*$', '', post.content, flags=re.MULTILINE)
    html_content = markdown.markdown(clean_markdown, extensions=['extra', 'tables'])
    
    post_data = {
        "title": post.title,
        "content": html_content,
        "excerpt": post.meta_description,
        "slug": post.slug,
        "status": "draft"  # Always saves as DRAFT
    }
    
    response = requests.post(
        api_url,
        auth=(os.getenv("WP_USER"), os.getenv("WP_APP_PASSWORD")),
        headers=WP_HEADERS,
        json=post_data,
        timeout=30
    )
    
    if response.status_code == 201:
        info = response.json()
        print("\n✅ SUCCESS! Draft saved to WordPress.")
        print(f"🔗 Click to review: {os.getenv('WP_URL').rstrip('/')}/wp-admin/post.php?post={info['id']}&action=edit")
    else:
        print(f"\n❌ Error sending to WordPress ({response.status_code}): {response.text}")

# --- PROGRAM EXECUTION ---

if __name__ == "__main__":
    chosen_topic = input("\nWhat is today's blog post topic? ")
    
    print("\n🔍 Fetching articles from the last 12 months on WordPress for internal linking...")
    site_posts = fetch_existing_wp_posts(limit=50)
    
    crew = Crew(
        agents=[researcher, writer, editor],
        tasks=[outline_task, writing_task, editing_task],
        process=Process.sequential,
        verbose=True
    )
    
    result = crew.kickoff(inputs={
        "topic": chosen_topic,
        "existing_posts": site_posts,
        "conclinica_facts": conclinica_facts
    })
    
    if result.pydantic:
        save_to_wordpress(result.pydantic)