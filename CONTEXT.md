# Stack Overflow Tag Suggestion

A proof of concept that reads the title of a Stack Overflow question and suggests the tags the author should attach to it.

## Language

### Data

**Post**:
One Stack Overflow question, identified by its post id (Posts of the new dataset, which have none, get one from their file name and line number). It carries one Title and 1 to 5 Tags.
_Avoid_: Question (ambiguous with the user's query), row, sample

**Title**:
The one-line text of a Post. It is the only input the models see.
_Avoid_: Question, text, body

**Tag**:
A topic label attached to a Post, such as `c#`, `jquery` or `maven`. A Post's Tags have no meaningful order.
_Avoid_: Label, category, class

**Tag Vocabulary**:
The set of Tags the models may suggest: every Tag carried by at least 10 Posts. Rarer Tags can never be suggested.
_Avoid_: Label set, classes, tag list

### Suggesting

**Author**:
The person writing a new Post who receives Tag Suggestions and chooses which ones to keep.
_Avoid_: User, client

**Administrator**:
A person on the allowlist who signs in to train models and decide which Model Versions are published.
_Avoid_: Admin user, owner, operator

**Tag Suggestion**:
The ranked list of at most 5 Tags, each with a confidence score, offered to the Author for one Title. It may be empty.
_Avoid_: Prediction, recommendation, output

**Precision Target**:
The required share of suggested Tags that are correct: 85% for the Classic Model, 75% for the BERT Model. It is the promise made to the Author.
_Avoid_: 85% probability, accuracy

**Confidence Threshold**:
The minimum score a Tag needs to appear in a Tag Suggestion. Each model has its own, chosen so that it meets the Precision Target.
_Avoid_: Cutoff, probability limit

**Coverage**:
The share of Posts whose Tag Suggestion is not empty. Among models that meet the Precision Target, higher Coverage is better.
_Avoid_: Recall, hit rate

**Coverage Target**:
The Coverage a model must reach on test, at the Precision Target, for the POC to succeed: 50%.
_Avoid_: Minimum coverage, success rate

### Models

**Classic Model**:
The tag suggester built with traditional machine learning on word and character features, without pretrained language models.
_Avoid_: Baseline, old-school model, ML model

**BERT Model**:
The tag suggester built by fine-tuning a small pretrained BERT-family transformer on Titles, light enough to be deployed.
_Avoid_: Deep model, DL model, transformer

### Publishing

**Model Version**:
The immutable result of one training of the Classic Model or the BERT Model, together with its measured results.
_Avoid_: Release, build, checkpoint

**Candidate**:
A Model Version that has been trained and measured but that Authors cannot use.
_Avoid_: Draft, staging model

**Published Version**:
The Model Version of a given model that Authors currently use. Each model has at most one, chosen by an Administrator.
_Avoid_: Active model, production model, latest

**Registry**:
The list of every Model Version, with the published one and the previous one of each model, and the
frequency and next date of the planned trainings. If a Published Version cannot be served, the app keeps
answering with the one before it.
_Avoid_: Catalog, manifest, database
