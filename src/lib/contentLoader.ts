import curriculumJson from '../generated/curriculum-manifest.json';
import type {
  AlgorithmRef,
  AssessmentTrackId,
  CodeReadingLab,
  CourseAssessment,
  CurriculumManifest,
  DebuggingLab,
  FormulaRef,
  GlossaryTerm,
  LessonPayload,
  LibraryEntry,
  ModelSelectionGuide,
  ProjectSpec,
  SearchIndexEntry,
  VerifiedExamplePayload,
} from '../types/curriculum';

export const curriculum = curriculumJson as CurriculumManifest;

const lessonModules = import.meta.glob('../generated/lessons/*.json');
const exampleModules = import.meta.glob('../generated/examples/*.json');
const topLevelGenerated = import.meta.glob('../generated/*.json');

export async function loadLessonPayload(lessonId: string): Promise<LessonPayload | null> {
  const key = `../generated/lessons/${lessonId}.json`;
  const loader = lessonModules[key];
  if (!loader) return null;
  const mod = (await loader()) as { default: LessonPayload };
  return mod.default;
}

export async function loadExamplePayload(lessonId: string): Promise<VerifiedExamplePayload | null> {
  const key = `../generated/examples/${lessonId}.json`;
  const loader = exampleModules[key];
  if (!loader) return null;
  const mod = (await loader()) as { default: VerifiedExamplePayload };
  return mod.default;
}

export async function loadSearchIndex(): Promise<SearchIndexEntry[]> {
  const loader = topLevelGenerated['../generated/search-index.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: SearchIndexEntry[] };
  return mod.default;
}

export async function loadGlossary(): Promise<GlossaryTerm[]> {
  const loader = topLevelGenerated['../generated/glossary.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: GlossaryTerm[] };
  return mod.default;
}

export async function loadAlgorithms(): Promise<AlgorithmRef[]> {
  const loader = topLevelGenerated['../generated/algorithms.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: AlgorithmRef[] };
  return mod.default;
}

export async function loadFormulas(): Promise<FormulaRef[]> {
  const loader = topLevelGenerated['../generated/formulas.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: FormulaRef[] };
  return mod.default;
}

export async function loadAssessments(): Promise<Partial<Record<AssessmentTrackId, CourseAssessment>>> {
  const loader = topLevelGenerated['../generated/assessments.json'];
  if (!loader) return {};
  const mod = (await loader()) as { default: Partial<Record<AssessmentTrackId, CourseAssessment>> };
  return mod.default;
}

export interface IslpSupplementaryData {
  title: string;
  source: string;
  description: string;
  topics: { id: string; title: string; summary: string }[];
}

export async function loadIslpSupplementary(): Promise<IslpSupplementaryData | null> {
  const loader = topLevelGenerated['../generated/islp-supplementary.json'];
  if (!loader) return null;
  const mod = (await loader()) as { default: IslpSupplementaryData };
  return mod.default;
}

export async function loadLibraries(): Promise<LibraryEntry[]> {
  const loader = topLevelGenerated['../generated/libraries.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: LibraryEntry[] };
  return mod.default;
}

export async function loadModelSelection(): Promise<ModelSelectionGuide | null> {
  const loader = topLevelGenerated['../generated/model-selection.json'];
  if (!loader) return null;
  const mod = (await loader()) as { default: ModelSelectionGuide };
  return mod.default;
}

export async function loadCodeReadingLabs(): Promise<CodeReadingLab[]> {
  const loader = topLevelGenerated['../generated/code-reading-labs.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: CodeReadingLab[] };
  return mod.default;
}

export async function loadDebuggingLabs(): Promise<DebuggingLab[]> {
  const loader = topLevelGenerated['../generated/debugging-labs.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: DebuggingLab[] };
  return mod.default;
}

export async function loadProjects(): Promise<ProjectSpec[]> {
  const loader = topLevelGenerated['../generated/projects.json'];
  if (!loader) return [];
  const mod = (await loader()) as { default: ProjectSpec[] };
  return mod.default;
}

export function assetPath(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const cleanRel = relativePath.replace(/^\/+/, '');
  return `${base}${cleanRel}`;
}

export function colabNotebookUrl(repoRelativePath: string): string {
  const cleanRel = repoRelativePath.replace(/^\/+/, '');
  return `https://colab.research.google.com/github/Nguyen-XuanTung/LearnAIWithTung/blob/main/${cleanRel}`;
}
