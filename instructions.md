Your report should be 5 to 7 pages long in PDF
• If you want to add more details (e.g., additional graphs, examples of your system’s output, etc)
beyond the 7-page limit, feel free to add an Appendix to your report for additional results

Your report entitled FinalReport.pdf
o A zip file called project.zip that contains the following in 1 directory called project/
▪ A README file that contains a 1 line description of each file in project/
▪ A Jupyter notebook (called project.ipynb) that can be run directly and that
demonstrates your project. Your notebook can import a sample of the data that
you used, import 1 or more models that you built, and generate examples of the
types of predictions or simulations your model can make. The notebook should
not take any longer than 1 minute to run in total (if you have models that
require a lot of training time, train them offline and just upload the models and
some sample data to illustrate them). Feel free to generate examples of your
model(s) in action, e.g., for reviews you could generate examples of reviews
where the models work well and reviews where the models work poorly.
▪ Also save a .html version of your notebook called project.html, showing the
outputs of all the cells in the notebook.
▪ Upload any data files needed to run project.ipynb – keep your data sets to 5MB
in total or or less. If your data file is large, create a smaller test data file for
submission.
▪ Also include a subdirectory called src (within the zipped project/ directory) with
all of the individual code (scripts, modules) for Python (or equivalent for other
languages) that your team wrote or adapted– these don’t need to be called by
the project.ipynb notebook but need to be in the src/ directory
▪ Note that we don’t necessarily plan to run all your code, but may want to look
and run parts of it.
o Individual Contribution
Each team member needs to submit a ½ page of additional text as an individual, titled
“IndividualContribution_ID.pdf” that provides an honest assessment of which parts of the
project you contributed to and which parts were worked on jointly. This should be written
individually – you may wish to discuss the plan of what you will write with your project
partner, but the page you write should be generated separately by each individual. I did this whole thing individually so just write it off of that fact.
1. Introduction and Problem Statement (1 or 2 paragraphs)
[This can be similar to what you wrote in your proposal or progress report]
A brief summary that summarizes your project and your main results (essentially like an abstract for a
technical paper). Define precisely what problem your project addressed. Write this section so that
anyone with a degree in computer science could understand clearly what you are talking about.
2. Related Work: (1 or 2 paragraphs)
Write 1 to 2 paragraphs describing what methods/algorithms have been used in the past to address this
problem. Provide a few references to research papers or articles that describe previous work on this
problem. Describe how your project fits in the context of earlier work, e.g., “we systematically evaluated
the performance of standard methods (as described in X, Y, and Z) on several data sets, rather than
developing new algorithms.”
3. Data Sets
[This should have considerable detail – make sure you include a good description of your data set(s) –
figures and tables are strongly encouraged. Can be an updated version of what you wrote before.]
If you used datasets other than the hand pose dataset collected in this class, describe what data set(s)
you used in the project – include references (e.g., URLs) for where you obtained the data if you can. Feel
free to include figures in this section.
4. Description of Technical Approach [at least 1 page]
Provide a description of the techniques and algorithms that made up the core of your project. For
example, if your project involved comparing different classification algorithms for image classification
then in this section you would list and briefly describe the classification algorithms you used. Be as clear
as you can about what versions of algorithms you used.
You can include descriptions of preprocessing software, API/crawling code, data cleaning scripts, etc.
Also feel free to include descriptions of algorithms and software you spent time on developing but that
did not end up being part of your final project for one reason or another.
It may be helpful to show a block diagram that shows how the different pieces of your system work
together.
4. Software [at least ½ a page]
[Note: this is intended to be a high-level description of your software, not the code itself. Separate this
section into subsections of (a) code or scripts you have written, (b) code or scripts written by others
that you used in your project (with attribution/references). Tables could also be used to summarize
the code]
Provide a list of the major pieces of project software and their functionality (general input/output
characteristics), both for (a) code you wrote, and (b) code from other people that you used. Feel free to
put this information in a table if it helps to organize the information this way.
5. Experiments and Evaluation [at least 1 page]
Describe in detail both (a) how you set up your experiments, including what metrics and methods you
used for evaluation (test sets, cross-validation, user studies, etc), and (b) what results you obtained
(ideally in the form of tables, graphs, etc), e.g., comparing the accuracies different methods and
baselines.
6. Discussion and Conclusion [at least ½ a page]
Discuss what insights you gained from the project. What did you learn about the algorithms you worked
with? what results agreed with your expectations? What did not agree with your expectations, i.e., was
surprising? What are the major limitations of current approaches to the problem you are trying to
address? If you were in charge of a research lab, what ideas and directions might you invest in over the
next year or two to try to make major progress on this problem? Feel free to be speculative in discussing
possible future directions.


Further resources to use is the comprehensive presentation I created with the project information at https://docs.google.com/presentation/d/124hB_rsMLWpKEZ3ZeVZ9UF5E-lPS-zyD/edit?slide=id.p1#slide=id.p1 . Use this resource to help create the report pdf as this has clear, direct, and human written information about the project.

For git the upstream repository is https://github.com/Jainormus/CS175_FinalProject.git. DO NOT INCLUDE YOUR SELF AS AN ATTRIBUTER. Create the commits and push them as you do the work needed to get this submission ready.

Be concise and straight forward don't talk in loops and speak confusingly. the linked slide presentation has good examples on writing. THe current file strugure has a progress folder that tracks implementation progress and notes/ which tracks learned things while implementing.