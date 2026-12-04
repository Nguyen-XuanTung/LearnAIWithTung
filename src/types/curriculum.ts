export type CourseId =
  | 'foundations'
  | 'machine-learning'
  | 'deep-learning'
  | 'computer-vision'
  | 'natural-language-processing';

export type Difficulty = 'beginner' | 'intermediate' | 'advanced';

export interface CourseMeta {
  id: CourseId;
  order: number;
  title: string;
  englishTitle: string;
  shortTitle: string;
  description: string;
  mandatoryCount: number;
  status: 'available';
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
  playground: string | null;
  extraPlaygrounds?: string[];
  isSupplementary: boolean;
}

export interface CurriculumManifest {
  version: number;
  productName: string;
  vietnameseName: string;
  tagline: string;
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
}

export interface CodingExercise {
  id: string;
  title: string;
  prompt: string;
  starterCode: string;
  sampleInput: string;
  sampleOutput: string;
  hints: string[];
  solution: string;
  rubric?: string[];
}

export type LearningTier = 'quick' | 'core' | 'deep';

export interface LessonTiers {
  quick: string;
  core: string;
  deep: string;
}

export interface LessonTierHeadings {
  quick: HeadingItem[];
  core: HeadingItem[];
  deep: HeadingItem[];
}

export interface LessonReadingStats {
  quickWords: number;
  coreWords: number;
  deepWords: number;
  defaultWords: number;
  totalWords: number;
  quickMinutes: number;
  coreMinutes: number;
}

export interface LessonPayload extends LessonMeta {
  markdown: string;
  headings: HeadingItem[];
  tiers?: LessonTiers;
  tierHeadings?: LessonTierHeadings;
  readingStats?: LessonReadingStats;
  diagramUrl: string;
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
  courseId: CourseId;
  title: string;
  description: string;
  questions: QuizQuestion[];
}
