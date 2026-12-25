use anyhow::Result;
use scraper::{Html, Selector};

pub async fn web_search(query: &str, limit: usize) -> Result<String> {
    let client = reqwest::Client::builder()
        .user_agent("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Mink/0.1")
        .build()?;
    let resp = client
        .post("https://html.duckduckgo.com/html/")
        .form(&[("q", query)])
        .send()
        .await?
        .text()
        .await?;

    let doc = Html::parse_document(&resp);
    let result_sel = Selector::parse(".result").unwrap();
    let title_sel = Selector::parse(".result__a").unwrap();
    let snippet_sel = Selector::parse(".result__snippet").unwrap();

    let mut out = String::new();
    for (idx, el) in doc.select(&result_sel).take(limit.max(1)).enumerate() {
        let title = el
            .select(&title_sel)
            .next()
            .map(|n| n.text().collect::<String>())
            .unwrap_or_default();
        let href = el
            .select(&title_sel)
            .next()
            .and_then(|n| n.value().attr("href"))
            .unwrap_or("");
        let snippet = el
            .select(&snippet_sel)
            .next()
            .map(|n| n.text().collect::<String>())
            .unwrap_or_default();
        out.push_str(&format!(
            "{}. **{}**\n   {}\n   {}\n\n",
            idx + 1,
            title.trim(),
            href.trim(),
            snippet.trim()
        ));
    }

    if out.is_empty() {
        Ok("No search results found.".into())
    } else {
        Ok(out)
    }
}

pub async fn web_fetch(url: &str) -> Result<String> {
    let client = reqwest::Client::builder()
        .user_agent("Mink/0.1")
        .build()?;
    let html = client.get(url).send().await?.text().await?;
    Ok(html_to_markdown(&html, 12_000))
}

pub fn html_to_markdown(html: &str, max_chars: usize) -> String {
    let doc = Html::parse_document(html);
    let body_sel = Selector::parse("main, article, body").unwrap();
    let root = doc.select(&body_sel).next();

    let mut lines = Vec::new();
    if let Some(el) = root {
        for text in el.text() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed);
            }
        }
    }
    let joined = lines.join("\n");
    if joined.len() > max_chars {
        let mut cut: String = joined.chars().take(max_chars).collect();
        cut.push_str("\n...[truncated]");
        cut
    } else {
        joined
    }
}
