import { Injectable, Logger } from '@nestjs/common';
import OpenAI from 'openai';

export interface ResumeData {
  profile: { name: string; email: string; location: string; links: string[] };
  summary: string;
  experience: Array<{
    companyName: string;
    startDate: string;
    endDate?: string;
    isPresentlyWorkingHere: boolean;
    jobTitle: string;
    achievements: string[];
  }>;
  skills: string[];
  education: Array<{
    schoolName: string;
    startDate: string;
    endDate?: string;
    isPresentlyStudyingHere: boolean;
    degreeName: string;
    fieldOfStudy: string;
    cgpa?: string;
    cgpaScale?: string;
  }>;
}

export interface TailorResult {
  initialResume: ResumeData;
  finalResume: ResumeData;
  differences: {
    summary: { from: string; to: string; changed: boolean };
    profile: Record<string, { from: unknown; to: unknown }>;
    experience: Array<{ index: number; achievements: Record<number, { from: string; to: string }> }>;
    skills: { added: string[]; removed: string[]; reordered: boolean };
    education: Array<{ index: number; from: ResumeData['education'][number]; to: ResumeData['education'][number] }>;
  };
}

@Injectable()
export class TailorService {
  private readonly logger = new Logger(TailorService.name);
  private readonly openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  private readonly model = process.env.OPENAI_MODEL ?? 'gpt-4o-mini';

  async tailorResume(resumeText: string, jobDescription: string): Promise<TailorResult | { error: string }> {
    try {
      // Parse first. The tailoring prompt is deliberately given validated JSON, not raw resume text.
      const initialResume = await this.complete<ResumeData>(this.parsePrompt(resumeText));
      const finalResume = await this.complete<ResumeData>(this.tailorPrompt(initialResume, jobDescription));

      this.assertNoInventedFacts(initialResume, finalResume);
      return { initialResume, finalResume, differences: this.differences(initialResume, finalResume) };
    } catch (error) {
      this.logger.warn(error instanceof Error ? error.message : String(error));
      return { error: 'The resume could not be parsed or tailored. Please try again.' };
    }
  }

  private async complete<T>(prompt: string): Promise<T> {
    const response = await this.openai.chat.completions.create({
      model: this.model,
      temperature: 0,
      response_format: { type: 'json_object' },
      messages: [
        { role: 'system', content: `Return JSON only. Use exactly this resume shape and no extra keys:\n${this.schema()}` },
        { role: 'user', content: prompt },
      ],
    });
    const content = response.choices[0]?.message?.content;
    if (!content) throw new Error('OpenAI returned an empty response');

    let value: unknown;
    try {
      value = JSON.parse(content.replace(/^```json\s*|\s*```$/g, ''));
    } catch {
      throw new Error('OpenAI returned invalid JSON');
    }
    this.assertResume(value);
    return value as T;
  }

  private parsePrompt(resumeText: string): string {
    return `Parse this resume into the requested structure. Preserve facts exactly and use empty strings for missing optional values. Do not infer anything.\n\n${resumeText}`;
  }

  private tailorPrompt(resume: ResumeData, jobDescription: string): string {
    return `Tailor the resume to this job description and return the complete structure. You may rewrite only summary and achievement wording using facts already present. You may reorder or remove skills, but may not add skills. Keep all experience and education entries and every company, date, title, school, degree, field, grade, link, and contact value exactly unchanged. Do not invent achievements, tools, responsibilities, metrics, or qualifications.\n\nRESUME:\n${JSON.stringify(resume)}\n\nJOB DESCRIPTION:\n${jobDescription}`;
  }

  private schema(): string {
    return JSON.stringify({
      profile: { name: '', email: '', location: '', links: [''] }, summary: '',
      experience: [{ companyName: '', startDate: '', endDate: '', isPresentlyWorkingHere: false, jobTitle: '', achievements: [''] }],
      skills: [''], education: [{ schoolName: '', startDate: '', endDate: '', isPresentlyStudyingHere: false, degreeName: '', fieldOfStudy: '', cgpa: '', cgpaScale: '' }],
    });
  }

  private assertResume(value: unknown): asserts value is ResumeData {
    if (!this.record(value) || !this.keys(value, ['profile', 'summary', 'experience', 'skills', 'education']) || !this.record(value.profile) || !this.keys(value.profile, ['name', 'email', 'location', 'links']) ||
      !this.str(value.profile.name) || !this.str(value.profile.email) || !this.str(value.profile.location) || !this.strings(value.profile.links) ||
      !this.str(value.summary) || !Array.isArray(value.experience) || !value.experience.every((x) => this.experience(x)) ||
      !this.strings(value.skills) || !Array.isArray(value.education) || !value.education.every((x) => this.education(x))) {
      throw new Error('OpenAI returned an invalid resume structure');
    }
  }

  private experience(x: unknown): boolean {
    return this.record(x) && this.keys(x, ['companyName', 'startDate', 'endDate', 'isPresentlyWorkingHere', 'jobTitle', 'achievements']) && this.str(x.companyName) && this.str(x.startDate) && (x.endDate === undefined || this.str(x.endDate)) &&
      typeof x.isPresentlyWorkingHere === 'boolean' && this.str(x.jobTitle) && this.strings(x.achievements);
  }

  private education(x: unknown): boolean {
    return this.record(x) && this.keys(x, ['schoolName', 'startDate', 'endDate', 'isPresentlyStudyingHere', 'degreeName', 'fieldOfStudy', 'cgpa', 'cgpaScale']) && this.str(x.schoolName) && this.str(x.startDate) && (x.endDate === undefined || this.str(x.endDate)) &&
      typeof x.isPresentlyStudyingHere === 'boolean' && this.str(x.degreeName) && this.str(x.fieldOfStudy) &&
      (x.cgpa === undefined || this.str(x.cgpa)) && (x.cgpaScale === undefined || this.str(x.cgpaScale));
  }

  private assertNoInventedFacts(initial: ResumeData, final: ResumeData): void {
    if (initial.experience.length !== final.experience.length || initial.education.length !== final.education.length) throw new Error('Model changed record counts');
    if (JSON.stringify(initial.profile) !== JSON.stringify(final.profile)) throw new Error('Model changed profile data');
    initial.experience.forEach((item, i) => {
      const result = final.experience[i];
      for (const key of ['companyName', 'startDate', 'endDate', 'isPresentlyWorkingHere', 'jobTitle'] as const) if (item[key] !== result[key]) throw new Error(`Model changed experience ${i}`);
      if (item.achievements.length !== result.achievements.length) throw new Error('Model changed achievement count');
    });
    initial.education.forEach((item, i) => {
      const result = final.education[i];
      if (JSON.stringify(item) !== JSON.stringify(result)) throw new Error(`Model changed education ${i}`);
    });
    const skills = new Set(initial.skills.map((x) => x.toLowerCase()));
    if (final.skills.some((x) => !skills.has(x.toLowerCase()))) throw new Error('Model invented a skill');
  }

  private differences(initial: ResumeData, final: ResumeData): TailorResult['differences'] {
    const profile: TailorResult['differences']['profile'] = {};
    for (const key of ['name', 'email', 'location', 'links'] as const) if (JSON.stringify(initial.profile[key]) !== JSON.stringify(final.profile[key])) profile[key] = { from: initial.profile[key], to: final.profile[key] };
    return {
      summary: { from: initial.summary, to: final.summary, changed: initial.summary !== final.summary }, profile,
      experience: initial.experience.flatMap((item, i) => {
        const achievements = Object.fromEntries(item.achievements.flatMap((from, j) => from === final.experience[i].achievements[j] ? [] : [[j, { from, to: final.experience[i].achievements[j] }]]));
        return Object.keys(achievements).length === 0 ? [] : [{ index: i, achievements }];
      }),
      skills: { added: final.skills.filter((x) => !initial.skills.includes(x)), removed: initial.skills.filter((x) => !final.skills.includes(x)), reordered: initial.skills.some((x, i) => x !== final.skills[i]) },
      education: initial.education.flatMap((from, i) => {
        const to = final.education[i];
        return JSON.stringify(from) === JSON.stringify(to) ? [] : [{ index: i, from, to }];
      }),
    };
  }

  private record(x: unknown): x is Record<string, any> { return typeof x === 'object' && x !== null && !Array.isArray(x); }
  private keys(x: Record<string, any>, expected: string[]): boolean { return Object.keys(x).every((key) => expected.includes(key)); }
  private str(x: unknown): x is string { return typeof x === 'string'; }
  private strings(x: unknown): x is string[] { return Array.isArray(x) && x.every((item) => this.str(item)); }
}
