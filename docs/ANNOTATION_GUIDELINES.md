# Annotation guidelines (version 2)

These follow the official SkillSpan guidelines (Zhang et al., 2022, Appendix B), shortened. The models learned from data
labeled that way, so using different rules here would count correct predictions as errors.

## The two labels
**KNOWLEDGE: something you have or know, but cannot physically do.** Tools, languages, frameworks, fields, methods,
industries, natural languages, degrees, licenses and certifications.
> **Python** · **relational databases** · **Agile** · **English** · **Bachelor's degree** in **Computer Science** · **driver's license**

**SKILL: something you do, or an attitude.** Starts with a verb, or is an (adjective +) noun.
> **develop clear visualizations** · **working in a team** · **communication skills** · **proactive**

If you really cannot decide between the two, choose SKILL.

## Boundaries
1. Keep spans short. Drop endings that only fit this one job: "**providing the best solution** for Siemens".
2. Leave out lead-in words and levels: "can", "will", "ability to", "strong", "excellent", "experience with",
   "advanced knowledge of", "proficient in", "fluent in".
3. Leave out articles at the start and punctuation at the end.
4. Keep "skills" or "knowledge" when the span makes no sense without it: "**personal skills**", "**communication skills**".
5. Include how something is done, but not where, when or for whom: "**solve technical challenges independently**",
   "**deliver first class customer service** to our guests".
6. Include parentheses that explain or abbreviate the item: "**Amazon Web Services (AWS)**".
7. A span stays within one sentence.

## Lists and "and"
- Separate items get separate spans: "**Python**, **Java** and **C++**"; "be **inquisitive** and **proactive**".
- Items sharing one final word are one span: "**application, data and infrastructure architecture**",
  "**communication and presentation skills**".
- Leave out "written", "verbal" and "oral": "excellent written and verbal **communication skills**".
- One verb with several objects is one span: "**coordinate parties and conferences**".
- Separate verb phrases get separate spans: "**write unit tests** and **review code**".

## SKILL and KNOWLEDGE together
- KNOWLEDGE inside a SKILL is labeled too: SKILL "**develop Python applications**" plus KNOWLEDGE "**Python**".
- Never put a SKILL inside another SKILL, or KNOWLEDGE inside other KNOWLEDGE.
- After a vague verb (use, follow, comply with, work with), label only the KNOWLEDGE: "work with **AWS infrastructure**".
- If an attitude contains a skill or knowledge, label only that part: "passion for **automation**", "enjoy **working in a team**".

## Label it
- Requirements, nice-to-haves, and what the intern will do or learn.
- Fields and industries the intern will work in, as KNOWLEDGE.
- Skills in project or team descriptions, but only if the intern is expected to have or use them.

## Do not label
- Job titles, even with a skill inside: "Java Engineer" stays unlabeled. The same goes for the posting's title.
- Skills, products or values that describe only the company or the team.
- Vague items: in "**Jest** or other test libraries", only "Jest" is labeled.
- Section headings such as "Computer Skills", "Reasoning Ability" or "Certificates, Licenses, Registrations".
  Label the specific items written under them instead.
- "Participate in" and "contribute to" statements with no concrete skill: "contribute to a collaborative environment".
- Years of experience, GPA, work authorization, clearance, pay, benefits, equal-opportunity text.

## Procedure
1. Read the whole posting once before labeling.
2. Do not look at any model's predictions on these postings until every one is labeled.
3. When unsure, follow the closest rule above and write the case down. Apply the same decision everywhere.
4. The second annotator labels five of the same postings alone, using only this document.
5. Compute agreement from the two independent versions **before** discussing differences.
6. Then settle the differences. The settled version is the gold standard.

# Relevance judging

For each query and posting pair, answer: **would a student who wrote this interest be glad to see this internship?**

- **1, relevant:** the intern's main work, or a substantial part of it, matches the interest.
- **0, not relevant:** the match is only a passing mention, the company's field, or one minor requirement.

Judge on the work described, not location, pay, dates or company. Never check which system returned a posting.
