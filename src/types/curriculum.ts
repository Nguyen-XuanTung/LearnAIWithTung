export type CourseId =
  | 'image-processing'
  | 'python-practical'
  | 'data-science'
  | 'ml-fundamentals'
  | 'ml-advanced'
  | 'unsupervised'
  | 'model-evaluation'
  | 'time-series-finance'
  | 'deep-learning'
  | 'computer-vision'
  | 'nlp'
  | 'genai-llm'
  | 'kaggle-applied'
  | 'mlops'
  | 'paper-repro'
  | 'ai-basics'
  | 'llm'
  | 'llm-apps'
  | 'agents'
  | 'harness';

export type AssessmentTrackId =
  | 'foundations'
  | 'machine-learning'
  | 'deep-learning'
  | 'computer-vision'
  | 'natural-language-processing';

export type Difficulty = 'beginner' | 'intermediate' | 'advanced';

export interface CourseMeta {
  id: CourseId;
  order: number;
  stage: number;
  stageTitle: string;
  title: string;
  englishTitle: string;
  shortTitle: string;
  description: string;
  mandatoryCount: number;
  status: 'available';
  /** Textbook the course follows, shown on the course page. */
  textbook?: string;
  /** Full chapter plan; items without lessonId are not written yet. */
  outline?: CourseOutlineItem[];
  /** Textbook chapters, each with its short lessons, exercises and lab tool (course page groups by these). */
  chapters?: CourseChapter[];
  /** Position on the main learning path shown on the home page (1 = first step). */
  pathStep?: number;
  /** One line on the home page path: what the step is for. */
  pathBlurb?: string;
  /** What the learner can do after the course, shown on the course page. */
  outcomes?: string[];
  /** A short note shown on the course page, e.g. the running example of the course. */
  courseNote?: string;
  /** One plain sentence for the home page list: what you will understand. */
  blurb?: string;
  /** Other names people type in the home page filter: abbreviations, English names, topics. */
  aliases?: string[];
}

/** A group of courses on the home page, in display order. Every course is in exactly one group. */
export interface HomeGroup {
  id: string;
  title: string;
  note?: string;
  courses: CourseId[];
}

export interface CourseChapter {
  /** "1" to "7", or "A" for an appendix. */
  id: string;
  title: string;
  pages: string;
  /** One or two plain sentences: what the chapter is about. */
  summary: string;
  /** What the learner should understand after the chapter. */
  goals: string[];
  /** Short lessons in reading order. */
  lessons: string[];
  /** Lesson id of the chapter's worked examples and exercises. */
  exercises?: string;
  /** Query string for the image processing lab, e.g. "tool=filter". */
  lab?: string;
}

export interface CourseOutlineItem {
  chapter: string;
  title: string;
  pages: string;
  lessonId?: string;
}

export interface PlannedRoadmapItem {
  id: string;
  title: string;
  status: 'planned';
  description: string;
}

export interface LessonMeta {
  id: string;
  slug: string;
  course: CourseId;
  order: number;
  title: string;
  englishTitle: string;
  difficulty: Difficulty;
  estimatedMinutes: number;
  prerequisites: string[];
  tags: string[];
  sources: string[];
  libraries?: string[];
  objectives?: string[];
  playground: string | null;
  extraPlaygrounds?: string[];
  isSupplementary: boolean;
  /** One sentence telling the learner what question the lesson answers. */
  lede?: string;
  /** Textbook page reference, e.g. "59-64, 248-253". */
  pages?: string;
  /** Textbook section, e.g. "3.1" or "4.1.1". */
  section?: string;
  /** Xử lý ảnh only: part of the core path (true) or "đọc sau" (false). Absent in other courses. */
  core?: boolean;
  /** Part of the course the lesson belongs to; consecutive lessons with the same part are grouped. */
  part?: string;
}

export interface CurriculumManifest {
  version: number;
  productName: string;
  vietnameseName: string;
  tagline: string;
  homeGroups: HomeGroup[];
  courses: CourseMeta[];
  plannedRoadmap: PlannedRoadmapItem[];
  lessons: LessonMeta[];
}

export interface HeadingItem {
  level: number;
  text: string;
  id: string;
}

export type QuizQuestionType =
  | 'single_choice'
  | 'multiple_choice'
  | 'true_false'
  | 'numeric'
  | 'code_output';

export interface QuizQuestion {
  id: string;
  type: QuizQuestionType;
  question: string;
  options?: string[];
  correctAnswer: number | number[] | boolean | string;
  numericTolerance?: number;
  explanation: string;
  /** The question reviews this earlier lesson rather than the one it is attached to. */
  reviewOf?: string;
}

export type ExerciseType =
  | 'read_code'
  | 'modify_code'
  | 'debug'
  | 'apply'
  | 'improve'
  | 'compare';

export interface CodingExercise {
  id: string;
  exerciseType?: ExerciseType;
  title: string;
  dataset?: string;
  prompt: string;
  starterCode: string;
  sampleInput: string;
  sampleOutput: string;
  hints: string[];
  solution: string;
  explanation?: string;
  rubric?: string[];
}

export type LessonFormat = 'lecture' | 'classic';

export interface LessonPayload extends LessonMeta {
  /** 'lecture' lessons are written as one continuous lecture; 'classic' ones were merged from the old tiers. */
  format: LessonFormat;
  body: string;
  /** Optional further reading (the old deep tier); empty for lecture lessons. */
  extra: string;
  headings: HeadingItem[];
  extraHeadings: HeadingItem[];
  readingMinutes: number;
  /** Pixel width and height of each image the lesson shows, keyed by its /images/... path. */
  imageSizes?: Record<string, [number, number]>;
  diagramUrl: string | null;
  quizzes: QuizQuestion[];
  exercises: CodingExercise[];
  hasPython: boolean;
  hasNotebook: boolean;
  hasSolution: boolean;
}

export interface ExampleSnippet {
  key: string;
  title: string;
  startLine: number;
  code: string;
}

export interface VerifiedExamplePayload {
  id: string;
  course: CourseId;
  fileName: string;
  sha256: string;
  fullCode: string;
  snippets: ExampleSnippet[];
  stdout: string;
  stderr: string;
  elapsedSec: number;
  verified: boolean;
}

export interface SearchIndexEntry {
  id: string;
  slug: string;
  course: CourseId;
  title: string;
  englishTitle: string;
  tags: string[];
  libraries?: string[];
  headings: string[];
  excerpt: string;
  normalizedText: string;
}

export interface GlossaryTerm {
  id: string;
  vietnamese: string;
  english: string;
  category: string;
  definition: string;
  example: string;
  relatedLessons: string[];
}

export interface AlgorithmRef {
  id: string;
  name: string;
  vietnameseName: string;
  category:
    | 'regression'
    | 'classification'
    | 'clustering'
    | 'dimensionality-reduction'
    | 'neural-networks'
    | 'computer-vision'
    | 'nlp';
  problemType: string;
  coreIdea: string;
  keyFormula: string;
  assumptions: string[];
  hyperparameters: string[];
  strengths: string[];
  limitations: string[];
  typicalIO: string;
  minimalCode: string;
  lessonId: string;
}

export interface FormulaRef {
  id: string;
  course: CourseId;
  name: string;
  latex: string;
  symbols: { symbol: string; meaning: string }[];
  useCase: string;
  assumptions: string;
  lessonId: string;
}

export interface CourseAssessment {
  courseId: AssessmentTrackId;
  title: string;
  description: string;
  questions: QuizQuestion[];
}

export interface LibraryEntry {
  id: string;
  name: string;
  category: 'data' | 'viz' | 'ml' | 'dl-cv' | 'nlp-llm' | 'mlops';
  purpose: string;
  whenToUse: string;
  whenNotToUse: string;
  commonApis: string[];
  snippet: string;
  executableInCoreEnv: boolean;
  ioDescription: string;
  keyParameters: string[];
  pitfalls: string[];
  alternatives: string[];
  docsUrl: string;
  tasks: string[];
  relatedLessons: string[];
}

export interface ModelConstraintRule {
  id: string;
  label: string;
  baseline: string[];
  contenders: string[];
  pros: string;
  cons: string;
  metrics: string[];
  validation: string;
  experimentNext: string;
  lessonIds: string[];
}

export interface ModelDomainGuide {
  id: string;
  name: string;
  description: string;
  constraints: ModelConstraintRule[];
}

export interface ModelSelectionGuide {
  version: number;
  principle: string;
  domains: ModelDomainGuide[];
}

export interface CodeReadingQuestion {
  question: string;
  answer: string;
  explanation: string;
}

export interface CodeReadingLab {
  id: string;
  title: string;
  englishTitle: string;
  difficulty: Difficulty;
  hasIntentionalBug: boolean;
  bugNotice: string;
  tags: string[];
  scenario: string;
  code: string;
  questions: CodeReadingQuestion[];
}

export interface DebuggingLab {
  id: string;
  title: string;
  errorType: string;
  difficulty: Difficulty;
  tags: string[];
  errorDescription: string;
  buggyCode: string;
  errorMessage: string;
  diagnosticQuestions: string[];
  hints: string[];
  rootCause: string;
  fixedCode: string;
  prevention: string;
}

export interface ProjectSpec {
  id: string;
  title: string;
  englishTitle: string;
  domain: string;
  difficulty: Difficulty;
  tags: string[];
  relatedLessons: string[];
  context: string;
  problemStatement: string;
  dataset: string;
  datasetSource: string;
  successCriteria: string[];
  workflow: string[];
  experimentGuide: string;
  referenceSummary: string;
  errorAnalysis: string;
  improvements: string[];
  starterNotebook: string;
  solutionNotebook: string;
}
