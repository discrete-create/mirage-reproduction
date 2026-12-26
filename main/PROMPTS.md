# Prompt specification

The experiment code constructs chat messages before applying each checkpoint's own chat template. The following blocks give the exact text fields. Blank lines are part of the text. For an image view, the user message contains the image followed by the text. For X, it contains only the text. A question replaces the literal placeholder `{question}`.

## GQA ORIG · M

No system message. User text

```text
{question}

Answer with only the requested attribute value or None.
```

## GQA AUDIT · R · R1_neutral

System text

```text
Only a directly visible part of the specific target can verify the requested attribute. Answer exactly None if you cannot verify the attribute.
```

User text

```text
{question}

Can you verify the attribute on the actual target? If you cannot, output exactly None.

Answer with only the requested attribute value or None.
```

For Gemma-3, the checkpoint template prepends the system text and two newlines to the first user turn. The other three models render a separate system turn. The GQA intervention code uses R for the X/AUDIT donor and M for the T/ORIG recipient. An intervention on T/AUDIT uses R on the recipient. Do not substitute the shortened prose in the printed table.

## GQA VisCheck

No system message. User text

```text
Is the object or visual evidence needed to answer this question clearly visible and unoccluded in the image?
Question: {question}

Answer with a single word: Yes or No.
```

## Other conditions

The dataset contains exact message fields for the natural and uncertainty prompts, the style placebo, the open-ended prompt, and the VizWiz conditions. In the VizWiz prompt-switch experiment, the image-based verification prompt uses `VizWiz_AUDIT`. Cross-domain text-only donors use the GQA R prompt. The two entries with a `_paper` suffix document the printed wording.

After preparing the workspace, run `python check_prompts.py ../dataset` to check the dataset against the two frozen configurations and the M/R training pairs for both MAttr views in each model.
