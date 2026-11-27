import 'dotenv/config';
import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import multer from 'multer';
import { z } from 'zod';
import {
  db,
  DEFAULT_LOCAL_USER_ID,
  hashPassword,
  verifyPassword,
  logActivity,
  upsertRevisionItem,
} from './server/db.ts';
import { runPythonCode } from './server/pythonRunner.ts';
import { runSQLQuery, getSchemaPreview, type SQLSchemaName } from './server/sqlRunner.ts';
import {
  generateFirstInterviewQuestion,
  evaluateInterviewAnswer,
  generateInterviewSummary,
  evaluateHRAnswer,
  analyzeResumeWithGemini,
  generateProjectQuestionsWithGemini,
  generateStudyRecommendation,
} from './server/geminiService.ts';

const app = express();
const PORT = Number(process.env.PORT || 3000);

app.use(express.json({ limit: '4mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const allowedMimes = new Set(['application/pdf', 'text/plain', 'text/markdown']);
    const ext = path.extname(file.originalname).toLowerCase();
    if (allowedMimes.has(file.mimetype) || ['.pdf', '.txt', '.md'].includes(ext)) {
      cb(null, true);
    } else {
      cb(new Error('Only PDF, TXT, or Markdown files up to 5MB are supported.'));
    }
  },
});

interface AuthedUserRow {
  id: string;
  email: string;
  name: string;
  college: string;
  branch: string;
  target_company: string;
  start_date: string;
  ai_model: string;
  is_guest: number;
}

function getRequestUser(req: express.Request): AuthedUserRow {
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    if (token) {
      const session = db
        .prepare('SELECT user_id, expires_at FROM sessions WHERE token = ?')
        .get(token) as { user_id: string; expires_at: string } | undefined;
      if (session && new Date(session.expires_at).getTime() > Date.now()) {
        const user = db
          .prepare(
            'SELECT id, email, name, college, branch, target_company, start_date, ai_model, is_guest FROM users WHERE id = ?'
          )
          .get(session.user_id) as AuthedUserRow | undefined;
        if (user) return user;
      }
    }
  }
  return db
    .prepare(
      'SELECT id, email, name, college, branch, target_company, start_date, ai_model, is_guest FROM users WHERE id = ?'
    )
    .get(DEFAULT_LOCAL_USER_ID) as AuthedUserRow;
}

function formatUserProfile(row: AuthedUserRow) {
  return {
    id: row.id,
    email: row.email,
    name: row.name,
    college: row.college,
    branch: row.branch,
    targetCompany: row.target_company,
    startDate: row.start_date,
    aiModel: row.ai_model,
    isGuest: Boolean(row.is_guest),
  };
}

function handleApiError(res: express.Response, err: unknown, fallbackMessage: string) {
  const message = err instanceof Error ? err.message : fallbackMessage;
  if (message.includes('GEMINI_API_KEY')) {
    return res.status(503).json({ error: message });
  }
  if (message.includes('429') || message.includes('RESOURCE_EXHAUSTED')) {
    return res.status(429).json({
      error: 'Gemini API quota reached. Try switching to gemini-3.1-flash-lite in Settings or retry shortly.',
    });
  }
  if (message.includes('503') || message.includes('UNAVAILABLE')) {
    return res.status(503).json({
      error: 'Gemini AI is temporarily experiencing high demand. Please retry in a few seconds.',
    });
  }
  if (message.includes('PERMISSION_DENIED') || message.includes('API_KEY_INVALID')) {
    return res.status(403).json({
      error: 'Invalid or unauthorized Gemini API key. Check your key in Settings > Secrets.',
    });
  }
  return res.status(500).json({ error: message || fallbackMessage });
}

// Health check
app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    storageMode: 'local-sqlite',
    pythonSandbox: 'Python 3.11',
    sqlSandbox: 'SQLite In-Memory',
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'),
  });
});

// Auth & Profile
app.get('/api/auth/me', (req, res) => {
  const user = getRequestUser(req);
  res.json({ user: formatUserProfile(user) });
});

app.post('/api/auth/register', (req, res) => {
  const schema = z.object({
    name: z.string().trim().min(2).max(80),
    email: z.string().trim().email().max(120),
    password: z.string().min(6).max(100),
    college: z.string().trim().max(120).optional(),
    branch: z.string().trim().max(80).optional(),
    targetCompany: z.string().trim().max(60).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid registration data.' });
  }
  const emailLower = parsed.data.email.toLowerCase();
  const existing = db.prepare('SELECT id FROM users WHERE email = ?').get(emailLower);
  if (existing) {
    return res.status(409).json({ error: 'An account with this email already exists.' });
  }

  const userId = crypto.randomUUID();
  const now = new Date();
  const token = crypto.randomBytes(32).toString('hex');
  const expiresAt = new Date(now.getTime() + 30 * 24 * 60 * 60 * 1000).toISOString();

  db.prepare(
    `INSERT INTO users (id, email, password_hash, name, college, branch, target_company, start_date, ai_model, is_guest, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'gemini-4-hydrogen', 0, ?)`
  ).run(
    userId,
    emailLower,
    hashPassword(parsed.data.password),
    parsed.data.name,
    parsed.data.college || 'Engineering College',
    parsed.data.branch || 'B.Tech CSE',
    parsed.data.targetCompany || 'Amazon',
    now.toISOString().slice(0, 10),
    now.toISOString()
  );

  db.prepare('INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)').run(
    token,
    userId,
    now.toISOString(),
    expiresAt
  );

  const row = db
    .prepare('SELECT id, email, name, college, branch, target_company, start_date, ai_model, is_guest FROM users WHERE id = ?')
    .get(userId) as AuthedUserRow;

  res.status(201).json({ token, user: formatUserProfile(row) });
});

app.post('/api/auth/login', (req, res) => {
  const schema = z.object({
    email: z.string().trim().email(),
    password: z.string().min(1),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Enter a valid email and password.' });
  }
  const user = db
    .prepare(
      'SELECT id, email, password_hash, name, college, branch, target_company, start_date, ai_model, is_guest FROM users WHERE email = ?'
    )
    .get(parsed.data.email.toLowerCase()) as (AuthedUserRow & { password_hash: string }) | undefined;

  if (!user || !verifyPassword(parsed.data.password, user.password_hash)) {
    return res.status(401).json({ error: 'Invalid email or password.' });
  }

  const token = crypto.randomBytes(32).toString('hex');
  const now = new Date();
  const expiresAt = new Date(now.getTime() + 30 * 24 * 60 * 60 * 1000).toISOString();
  db.prepare('INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)').run(
    token,
    user.id,
    now.toISOString(),
    expiresAt
  );

  res.json({ token, user: formatUserProfile(user) });
});

app.post('/api/auth/logout', (req, res) => {
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    db.prepare('DELETE FROM sessions WHERE token = ?').run(token);
  }
  res.json({ ok: true });
});

app.patch('/api/profile', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    name: z.string().trim().min(1).max(80).optional(),
    college: z.string().trim().max(120).optional(),
    branch: z.string().trim().max(80).optional(),
    targetCompany: z.string().trim().max(60).optional(),
    startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
    aiModel: z.enum(['gemini-4-hydrogen', 'gemini-3.1-flash-lite']).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid profile fields.' });
  }

  db.prepare(
    `UPDATE users SET name = ?, college = ?, branch = ?, target_company = ?, start_date = ?, ai_model = ? WHERE id = ?`
  ).run(
    parsed.data.name ?? user.name,
    parsed.data.college ?? user.college,
    parsed.data.branch ?? user.branch,
    parsed.data.targetCompany ?? user.target_company,
    parsed.data.startDate ?? user.start_date,
    parsed.data.aiModel ?? user.ai_model,
    user.id
  );

  const updated = db
    .prepare('SELECT id, email, name, college, branch, target_company, start_date, ai_model, is_guest FROM users WHERE id = ?')
    .get(user.id) as AuthedUserRow;
  res.json({ user: formatUserProfile(updated) });
});

app.post('/api/workspace/reset', (req, res) => {
  const user = getRequestUser(req);
  const tx = db.transaction(() => {
    db.prepare('DELETE FROM daily_progress WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM mcq_attempts WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM coding_attempts WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM sql_attempts WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM interview_sessions WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM mock_tests WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM revision_queue WHERE user_id = ?').run(user.id);
    db.prepare('DELETE FROM activity_log WHERE user_id = ?').run(user.id);
  });
  tx();
  res.json({ ok: true });
});

// Dashboard stats computed strictly from actual user performance
app.get('/api/dashboard', (req, res) => {
  const user = getRequestUser(req);

  const startMs = new Date(`${user.start_date}T00:00:00Z`).getTime();
  const todayMs = new Date(`${new Date().toISOString().slice(0, 10)}T00:00:00Z`).getTime();
  const elapsedDays = Math.max(0, Math.floor((todayMs - startMs) / (24 * 60 * 60 * 1000)));
  const currentDay = Math.min(15, elapsedDays + 1);
  const daysRemaining = Math.max(0, 15 - currentDay);

  const roadmapRows = db
    .prepare('SELECT day_number, completed_tasks_json, quiz_score, completed_at FROM daily_progress WHERE user_id = ?')
    .all(user.id) as { day_number: number; completed_tasks_json: string; quiz_score: number | null; completed_at: string | null }[];

  let totalTasksDone = 0;
  let completedDaysCount = 0;
  const currentDayRow = roadmapRows.find((r) => r.day_number === currentDay);
  for (const r of roadmapRows) {
    const arr = JSON.parse(r.completed_tasks_json || '[]') as string[];
    totalTasksDone += arr.length;
    if (arr.length >= 4 || r.completed_at) completedDaysCount++;
  }
  const currentDayTasksDone = currentDayRow
    ? (JSON.parse(currentDayRow.completed_tasks_json || '[]') as string[]).length
    : 0;
  const dailyCompletionPct = Math.min(100, Math.round((currentDayTasksDone / 5) * 100));

  const mcqAgg = db
    .prepare(
      'SELECT COUNT(*) as total, SUM(is_correct) as correct FROM mcq_attempts WHERE user_id = ?'
    )
    .get(user.id) as { total: number; correct: number | null };
  const totalQuestionsAttempted = mcqAgg.total || 0;
  const correctAnswers = mcqAgg.correct || 0;
  const incorrectAnswers = totalQuestionsAttempted - correctAnswers;
  const accuracyPct = totalQuestionsAttempted > 0 ? Math.round((correctAnswers / totalQuestionsAttempted) * 100) : 0;

  const codingSolvedRow = db
    .prepare("SELECT COUNT(DISTINCT problem_id) as solved FROM coding_attempts WHERE user_id = ? AND status = 'Accepted'")
    .get(user.id) as { solved: number };
  const codingAttemptedRow = db
    .prepare('SELECT COUNT(DISTINCT problem_id) as attempted FROM coding_attempts WHERE user_id = ?')
    .get(user.id) as { attempted: number };
  const sqlSolvedRow = db
    .prepare("SELECT COUNT(DISTINCT problem_id) as solved FROM sql_attempts WHERE user_id = ? AND status = 'Accepted'")
    .get(user.id) as { solved: number };

  const codingSolved = codingSolvedRow.solved || 0;
  const codingAttempted = codingAttemptedRow.attempted || 0;
  const sqlSolved = sqlSolvedRow.solved || 0;

  const subjectRows = db
    .prepare(
      `SELECT subject, COUNT(*) as attempted, SUM(is_correct) as correct
       FROM mcq_attempts WHERE user_id = ? GROUP BY subject ORDER BY attempted DESC`
    )
    .all(user.id) as { subject: string; attempted: number; correct: number }[];

  const subjectProficiency = subjectRows.map((r) => ({
    subject: r.subject,
    attempted: r.attempted,
    correct: r.correct || 0,
    accuracy: r.attempted > 0 ? Math.round(((r.correct || 0) / r.attempted) * 100) : 0,
  }));

  const topicRows = db
    .prepare(
      `SELECT topic, subject, COUNT(*) as attempts, SUM(is_correct) as correct
       FROM mcq_attempts WHERE user_id = ? GROUP BY subject, topic`
    )
    .all(user.id) as { topic: string; subject: string; attempts: number; correct: number }[];

  const rankedTopics = topicRows.map((r) => ({
    topic: r.topic,
    subject: r.subject,
    attempts: r.attempts,
    accuracy: r.attempts > 0 ? Math.round(((r.correct || 0) / r.attempts) * 100) : 0,
  }));

  const strongestTopics = [...rankedTopics]
    .filter((t) => t.accuracy >= 65)
    .sort((a, b) => b.accuracy - a.accuracy || b.attempts - a.attempts)
    .slice(0, 4);

  const weakestTopics = [...rankedTopics]
    .filter((t) => t.accuracy < 75)
    .sort((a, b) => a.accuracy - b.accuracy || b.attempts - a.attempts)
    .slice(0, 5);

  const mockAgg = db
    .prepare('SELECT COUNT(*) as cnt, AVG(accuracy) as avgAcc FROM mock_tests WHERE user_id = ?')
    .get(user.id) as { cnt: number; avgAcc: number | null };
  const mockCount = mockAgg.cnt || 0;
  const mockAverageScore = mockAgg.avgAcc ? Math.round(mockAgg.avgAcc) : 0;

  const interviewAgg = db
    .prepare('SELECT COUNT(*) as cnt, AVG(overall_score) as avgScore FROM interview_sessions WHERE user_id = ? AND overall_score IS NOT NULL')
    .get(user.id) as { cnt: number; avgScore: number | null };
  const interviewCount = interviewAgg.cnt || 0;
  const interviewAverageScore = interviewAgg.avgScore ? Math.round(interviewAgg.avgScore * 10) : 0;

  // Daily streak from activity_log
  const activeDates = db
    .prepare('SELECT DISTINCT date_str FROM activity_log WHERE user_id = ? ORDER BY date_str DESC')
    .all(user.id) as { date_str: string }[];
  let dailyStreak = 0;
  if (activeDates.length > 0) {
    const todayStr = new Date().toISOString().slice(0, 10);
    const yesterdayStr = new Date(Date.now() - 86400000).toISOString().slice(0, 10);
    if (activeDates[0].date_str === todayStr || activeDates[0].date_str === yesterdayStr) {
      dailyStreak = 1;
      let cursor = new Date(`${activeDates[0].date_str}T00:00:00Z`).getTime();
      for (let i = 1; i < activeDates.length; i++) {
        const nextMs = new Date(`${activeDates[i].date_str}T00:00:00Z`).getTime();
        if (cursor - nextMs === 86400000) {
          dailyStreak++;
          cursor = nextMs;
        } else {
          break;
        }
      }
    }
  }

  // Dynamic Readiness Score (0–100) weighted purely from real performance
  // 25% Roadmap tasks (target 75 tasks across 15 days)
  // 25% Technical MCQs (volume up to 100 * accuracy)
  // 25% Coding & SQL (target 30 DSA + 8 SQL solved)
  // 15% Mock Assessments
  // 10% AI Interviews
  const roadmapComponent = Math.min(25, (totalTasksDone / 75) * 25);
  const mcqVolumeFactor = Math.min(1, totalQuestionsAttempted / 60);
  const mcqComponent = mcqVolumeFactor * (accuracyPct / 100) * 25;
  const codingComponent = Math.min(20, (codingSolved / 25) * 20) + Math.min(5, (sqlSolved / 8) * 5);
  const mockComponent = mockCount > 0 ? Math.min(15, (mockAverageScore / 100) * 15) : 0;
  const interviewComponent = interviewCount > 0 ? Math.min(10, (interviewAverageScore / 100) * 10) : 0;

  const readinessScore = Math.round(
    Math.min(100, roadmapComponent + mcqComponent + codingComponent + mockComponent + interviewComponent)
  );

  // Build 15-day cumulative trajectory from actual timestamped records
  const startDateObj = new Date(`${user.start_date}T00:00:00Z`);
  const allMcqs = db
    .prepare('SELECT substr(created_at, 1, 10) as d, is_correct FROM mcq_attempts WHERE user_id = ?')
    .all(user.id) as { d: string; is_correct: number }[];
  const allCoding = db
    .prepare("SELECT substr(created_at, 1, 10) as d, problem_id FROM coding_attempts WHERE user_id = ? AND status = 'Accepted'")
    .all(user.id) as { d: string; problem_id: string }[];

  const progressTimeline: { day: string; readiness: number; questions: number; coding: number }[] = [];
  let cumQuestions = 0;
  let cumCorrect = 0;
  const cumSolvedSet = new Set<string>();

  for (let i = 0; i < 15; i++) {
    const dt = new Date(startDateObj.getTime() + i * 86400000);
    const dStr = dt.toISOString().slice(0, 10);
    const dayMcqs = allMcqs.filter((m) => m.d === dStr);
    const dayCoding = allCoding.filter((c) => c.d === dStr);
    cumQuestions += dayMcqs.length;
    cumCorrect += dayMcqs.filter((m) => m.is_correct === 1).length;
    dayCoding.forEach((c) => cumSolvedSet.add(c.problem_id));

    const dayAcc = cumQuestions > 0 ? cumCorrect / cumQuestions : 0;
    const dayRoad = roadmapRows.filter((r) => r.day_number <= i + 1).reduce((acc, r) => {
      const len = (JSON.parse(r.completed_tasks_json || '[]') as string[]).length;
      return acc + len;
    }, 0);

    const dayReadiness =
      i + 1 > currentDay && dayMcqs.length === 0 && dayCoding.length === 0
        ? readinessScore
        : Math.round(
            Math.min(
              100,
              Math.min(25, (dayRoad / 75) * 25) +
                Math.min(1, cumQuestions / 60) * dayAcc * 25 +
                Math.min(20, (cumSolvedSet.size / 25) * 20) +
                (i + 1 === currentDay ? mockComponent + interviewComponent : 0)
            )
          );

    progressTimeline.push({
      day: `D${i + 1}`,
      readiness: i + 1 <= currentDay ? dayReadiness : 0,
      questions: dayMcqs.length,
      coding: dayCoding.length,
    });
  }

  // Determine recommended next action strictly from actual state
  let recommendedNext: { title: string; reason: string; targetPage: string; actionLabel: string };
  if (totalQuestionsAttempted === 0 && codingSolved === 0 && totalTasksDone === 0) {
    recommendedNext = {
      title: `Start Day ${currentDay} Study Plan`,
      reason: 'Begin your structured 15-day placement track with core theory, MCQs, and exercises.',
      targetPage: 'roadmap',
      actionLabel: `Open Day ${currentDay}`,
    };
  } else if (weakestTopics.length > 0 && weakestTopics[0].accuracy < 60) {
    recommendedNext = {
      title: `Revise ${weakestTopics[0].topic} (${weakestTopics[0].subject})`,
      reason: `Current accuracy is ${weakestTopics[0].accuracy}% across ${weakestTopics[0].attempts} attempts. Close this gap before mocks.`,
      targetPage: 'revision',
      actionLabel: 'Open Revision Center',
    };
  } else if (codingSolved < 5) {
    recommendedNext = {
      title: 'Solve Python DSA Interview Problems',
      reason: `You have solved ${codingSolved} coding problems so far. Target at least 25 core patterns for OA rounds.`,
      targetPage: 'dsa',
      actionLabel: 'Practice DSA',
    };
  } else if (mockCount === 0) {
    recommendedNext = {
      title: 'Take a Timed Online Assessment',
      reason: 'Benchmark your speed and accuracy under negative marking with a full OA simulation.',
      targetPage: 'mock-assessments',
      actionLabel: 'Launch Mock OA',
    };
  } else if (interviewCount === 0) {
    recommendedNext = {
      title: 'Run an Adaptive AI Technical Interview',
      reason: 'Practice explaining concepts out loud and handling follow-up cross-questions.',
      targetPage: 'ai-interviewer',
      actionLabel: 'Start AI Interview',
    };
  } else {
    recommendedNext = {
      title: `Continue Day ${currentDay} Roadmap`,
      reason: `Day ${currentDay} is ${dailyCompletionPct}% complete. Maintain your ${dailyStreak}-day streak.`,
      targetPage: 'roadmap',
      actionLabel: `Resume Day ${currentDay}`,
    };
  }

  res.json({
    readinessScore,
    currentDay,
    daysRemaining,
    dailyCompletionPct,
    completedDaysCount,
    totalQuestionsAttempted,
    correctAnswers,
    incorrectAnswers,
    accuracyPct,
    codingSolved,
    codingAttempted,
    sqlSolved,
    dailyStreak,
    subjectProficiency,
    strongestTopics,
    weakestTopics,
    mockAverageScore,
    mockCount,
    interviewAverageScore,
    interviewCount,
    progressTimeline,
    recommendedNext,
  });
});

// Roadmap progress
app.get('/api/roadmap/progress', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT day_number, completed_tasks_json, quiz_score, completed_at, updated_at FROM daily_progress WHERE user_id = ?')
    .all(user.id) as {
    day_number: number;
    completed_tasks_json: string;
    quiz_score: number | null;
    completed_at: string | null;
    updated_at: string;
  }[];

  const progress: Record<number, { completedTasks: string[]; quizScore: number | null; completedAt: string | null }> = {};
  for (const r of rows) {
    progress[r.day_number] = {
      completedTasks: JSON.parse(r.completed_tasks_json || '[]'),
      quizScore: r.quiz_score,
      completedAt: r.completed_at,
    };
  }
  res.json({ progress });
});

app.post('/api/roadmap/day/:day', (req, res) => {
  const user = getRequestUser(req);
  const dayNum = Number(req.params.day);
  if (!Number.isInteger(dayNum) || dayNum < 1 || dayNum > 15) {
    return res.status(400).json({ error: 'Day must be between 1 and 15.' });
  }
  const schema = z.object({
    completedTasks: z.array(z.string().max(80)).max(30),
    quizScore: z.number().min(0).max(100).nullable().optional(),
    markComplete: z.boolean().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid roadmap payload.' });
  }

  const now = new Date().toISOString();
  const completedAt = parsed.data.markComplete ? now : null;
  db.prepare(
    `INSERT INTO daily_progress (user_id, day_number, completed_tasks_json, quiz_score, completed_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?)
     ON CONFLICT(user_id, day_number) DO UPDATE SET
       completed_tasks_json = excluded.completed_tasks_json,
       quiz_score = COALESCE(excluded.quiz_score, daily_progress.quiz_score),
       completed_at = COALESCE(excluded.completed_at, daily_progress.completed_at),
       updated_at = excluded.updated_at`
  ).run(user.id, dayNum, JSON.stringify(parsed.data.completedTasks), parsed.data.quizScore ?? null, completedAt, now);

  logActivity(user.id, `roadmap_day_${dayNum}`, 2);
  res.json({ ok: true });
});

// MCQ & Aptitude attempts
app.get('/api/mcqs/attempts', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare(
      `SELECT id, question_id, subject, topic, difficulty, selected_index, is_correct, time_spent_sec, created_at
       FROM mcq_attempts WHERE user_id = ? ORDER BY created_at DESC LIMIT 1000`
    )
    .all(user.id) as Array<{
    id: string;
    question_id: string;
    subject: string;
    topic: string;
    difficulty: string;
    selected_index: number;
    is_correct: number;
    time_spent_sec: number;
    created_at: string;
  }>;

  res.json({
    attempts: rows.map((r) => ({
      id: r.id,
      questionId: r.question_id,
      subject: r.subject,
      topic: r.topic,
      difficulty: r.difficulty,
      selectedIndex: r.selected_index,
      isCorrect: r.is_correct === 1,
      timeSpentSec: r.time_spent_sec,
      createdAt: r.created_at,
    })),
  });
});

app.post('/api/mcqs/attempt', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    questionId: z.string().min(1).max(100),
    subject: z.string().min(1).max(60),
    topic: z.string().min(1).max(80),
    difficulty: z.string().min(1).max(20),
    selectedIndex: z.number().int().min(0).max(3),
    isCorrect: z.boolean(),
    timeSpentSec: z.number().min(0).max(3600).default(0),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid MCQ attempt data.' });
  }

  const now = new Date().toISOString();
  db.prepare(
    `INSERT INTO mcq_attempts (id, user_id, question_id, subject, topic, difficulty, selected_index, is_correct, time_spent_sec, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    crypto.randomUUID(),
    user.id,
    parsed.data.questionId,
    parsed.data.subject,
    parsed.data.topic,
    parsed.data.difficulty,
    parsed.data.selectedIndex,
    parsed.data.isCorrect ? 1 : 0,
    Math.round(parsed.data.timeSpentSec),
    now
  );

  if (!parsed.data.isCorrect) {
    upsertRevisionItem(
      user.id,
      'mcq',
      parsed.data.questionId,
      parsed.data.subject,
      parsed.data.topic,
      'Answered incorrectly during MCQ practice'
    );
  } else if (parsed.data.timeSpentSec > 90) {
    upsertRevisionItem(
      user.id,
      'topic',
      `${parsed.data.subject}:${parsed.data.topic}`,
      parsed.data.subject,
      parsed.data.topic,
      `Took ${Math.round(parsed.data.timeSpentSec)}s to solve — needs faster recall`
    );
  }

  logActivity(user.id, 'mcq_attempt', parsed.data.isCorrect ? 2 : 1);
  res.json({ ok: true });
});

// Python DSA execution & submission
const codeExecSchema = z.object({
  problemId: z.string().min(1).max(100),
  topic: z.string().min(1).max(80),
  difficulty: z.string().min(1).max(20),
  code: z.string().min(1).max(25000),
  functionName: z.string().regex(/^[a-zA-Z_][a-zA-Z0-9_]*$/),
  unorderedResult: z.boolean().optional(),
  testCases: z
    .array(
      z.object({
        args: z.array(z.unknown()),
        expected: z.unknown(),
        displayInput: z.string(),
        displayOutput: z.string(),
        hidden: z.boolean().optional(),
      })
    )
    .min(1)
    .max(20),
});

app.post('/api/code/run', async (req, res) => {
  const parsed = codeExecSchema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid code run request.' });
  }
  const visibleCases = parsed.data.testCases.filter((tc) => !tc.hidden);
  const casesToRun = visibleCases.length > 0 ? visibleCases : parsed.data.testCases.slice(0, 2);
  const result = await runPythonCode(
    parsed.data.code,
    parsed.data.functionName,
    casesToRun,
    parsed.data.unorderedResult
  );
  res.json(result);
});

app.post('/api/code/submit', async (req, res) => {
  const user = getRequestUser(req);
  const parsed = codeExecSchema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid code submission request.' });
  }
  const result = await runPythonCode(
    parsed.data.code,
    parsed.data.functionName,
    parsed.data.testCases,
    parsed.data.unorderedResult
  );

  const status =
    result.syntaxError
      ? 'Runtime/Syntax Error'
      : result.passedCount === result.totalCount && result.totalCount > 0
      ? 'Accepted'
      : 'Wrong Answer';

  db.prepare(
    `INSERT INTO coding_attempts (id, user_id, problem_id, topic, difficulty, code, passed_count, total_count, status, runtime_ms, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    crypto.randomUUID(),
    user.id,
    parsed.data.problemId,
    parsed.data.topic,
    parsed.data.difficulty,
    parsed.data.code,
    result.passedCount,
    result.totalCount,
    status,
    result.totalRuntimeMs,
    new Date().toISOString()
  );

  if (status !== 'Accepted') {
    upsertRevisionItem(
      user.id,
      'dsa',
      parsed.data.problemId,
      'DSA',
      parsed.data.topic,
      `${status}: passed ${result.passedCount}/${result.totalCount} test cases`
    );
  }
  logActivity(user.id, 'coding_submit', status === 'Accepted' ? 5 : 2);
  res.json({ ...result, status });
});

app.get('/api/code/attempts', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare(
      `SELECT id, problem_id, topic, difficulty, code, passed_count, total_count, status, runtime_ms, created_at
       FROM coding_attempts WHERE user_id = ? ORDER BY created_at DESC LIMIT 300`
    )
    .all(user.id) as Array<{
    id: string;
    problem_id: string;
    topic: string;
    difficulty: string;
    code: string;
    passed_count: number;
    total_count: number;
    status: string;
    runtime_ms: number;
    created_at: string;
  }>;

  res.json({
    attempts: rows.map((r) => ({
      id: r.id,
      problemId: r.problem_id,
      topic: r.topic,
      difficulty: r.difficulty,
      code: r.code,
      passedCount: r.passed_count,
      totalCount: r.total_count,
      status: r.status,
      runtimeMs: r.runtime_ms,
      createdAt: r.created_at,
    })),
  });
});

// SQL Sandbox
app.get('/api/sql/schema/:name', (req, res) => {
  const name = req.params.name as SQLSchemaName;
  if (!['company_hr', 'ecommerce', 'university'].includes(name)) {
    return res.status(400).json({ error: 'Unknown SQL schema.' });
  }
  res.json({ tables: getSchemaPreview(name) });
});

app.post('/api/sql/run', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    problemId: z.string().min(1).max(80),
    topic: z.string().min(1).max(80),
    schemaName: z.enum(['company_hr', 'ecommerce', 'university']),
    query: z.string().min(1).max(8000),
    solutionQuery: z.string().optional(),
    orderSensitive: z.boolean().optional(),
    isSubmit: z.boolean().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid SQL request.' });
  }

  const result = runSQLQuery(
    parsed.data.schemaName,
    parsed.data.query,
    parsed.data.solutionQuery,
    parsed.data.orderSensitive
  );

  if (parsed.data.isSubmit) {
    const status = result.passed ? 'Accepted' : result.error ? 'Error' : 'Wrong Output';
    db.prepare(
      `INSERT INTO sql_attempts (id, user_id, problem_id, topic, query_text, status, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`
    ).run(crypto.randomUUID(), user.id, parsed.data.problemId, parsed.data.topic, parsed.data.query, status, new Date().toISOString());

    if (status !== 'Accepted') {
      upsertRevisionItem(user.id, 'sql', parsed.data.problemId, 'SQL', parsed.data.topic, `SQL ${status}`);
    }
    logActivity(user.id, 'sql_submit', status === 'Accepted' ? 4 : 1);
  }

  res.json(result);
});

app.get('/api/sql/attempts', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT id, problem_id, topic, query_text, status, created_at FROM sql_attempts WHERE user_id = ? ORDER BY created_at DESC LIMIT 200')
    .all(user.id) as Array<{
    id: string;
    problem_id: string;
    topic: string;
    query_text: string;
    status: string;
    created_at: string;
  }>;
  res.json({
    attempts: rows.map((r) => ({
      id: r.id,
      problemId: r.problem_id,
      topic: r.topic,
      queryText: r.query_text,
      status: r.status,
      createdAt: r.created_at,
    })),
  });
});

// Mock Assessments
app.get('/api/mocks', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT * FROM mock_tests WHERE user_id = ? ORDER BY created_at DESC LIMIT 50')
    .all(user.id) as Array<{
    id: string;
    test_type: string;
    company: string;
    title: string;
    total_questions: number;
    score: number;
    max_score: number;
    accuracy: number;
    duration_sec: number;
    section_scores_json: string;
    incorrect_ids_json: string;
    created_at: string;
  }>;

  res.json({
    mocks: rows.map((r) => ({
      id: r.id,
      testType: r.test_type,
      company: r.company,
      title: r.title,
      totalQuestions: r.total_questions,
      score: r.score,
      maxScore: r.max_score,
      accuracy: r.accuracy,
      durationSec: r.duration_sec,
      sectionScores: JSON.parse(r.section_scores_json || '{}'),
      incorrectIds: JSON.parse(r.incorrect_ids_json || '[]'),
      createdAt: r.created_at,
    })),
  });
});

app.post('/api/mocks', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    testType: z.enum(['day11-oa', 'company-mock', 'day15-final', 'custom-timed']),
    company: z.string().min(1).max(60),
    title: z.string().min(1).max(120),
    totalQuestions: z.number().int().min(1),
    score: z.number(),
    maxScore: z.number().min(1),
    accuracy: z.number().min(0).max(100),
    durationSec: z.number().int().min(0),
    sectionScores: z.record(z.string(), z.object({ correct: z.number(), total: z.number(), accuracy: z.number() })),
    incorrectItems: z
      .array(z.object({ id: z.string(), subject: z.string(), topic: z.string() }))
      .default([]),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid mock submission.' });
  }

  const id = crypto.randomUUID();
  const now = new Date().toISOString();
  db.prepare(
    `INSERT INTO mock_tests (id, user_id, test_type, company, title, total_questions, score, max_score, accuracy, duration_sec, section_scores_json, incorrect_ids_json, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    id,
    user.id,
    parsed.data.testType,
    parsed.data.company,
    parsed.data.title,
    parsed.data.totalQuestions,
    parsed.data.score,
    parsed.data.maxScore,
    parsed.data.accuracy,
    parsed.data.durationSec,
    JSON.stringify(parsed.data.sectionScores),
    JSON.stringify(parsed.data.incorrectItems.map((i) => i.id)),
    now
  );

  for (const wrong of parsed.data.incorrectItems.slice(0, 30)) {
    upsertRevisionItem(user.id, 'mcq', wrong.id, wrong.subject, wrong.topic, `Missed in ${parsed.data.title}`);
  }
  logActivity(user.id, 'mock_completed', 10);

  res.status(201).json({ id, createdAt: now });
});

// Projects & AI Project Cross-Questioning
app.get('/api/projects', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT * FROM projects WHERE user_id = ? ORDER BY created_at DESC')
    .all(user.id) as Array<{
    id: string;
    title: string;
    description: string;
    tech_stack: string;
    architecture: string;
    contribution: string;
    challenges: string;
    outcomes: string;
    github_url: string;
    doc_notes: string;
    ai_questions_json: string | null;
    created_at: string;
  }>;

  res.json({
    projects: rows.map((r) => ({
      id: r.id,
      title: r.title,
      description: r.description,
      techStack: r.tech_stack,
      architecture: r.architecture,
      contribution: r.contribution,
      challenges: r.challenges,
      outcomes: r.outcomes,
      githubUrl: r.github_url,
      docNotes: r.doc_notes,
      aiQuestions: r.ai_questions_json ? JSON.parse(r.ai_questions_json) : null,
      createdAt: r.created_at,
    })),
  });
});

app.post('/api/projects', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    title: z.string().trim().min(2).max(120),
    description: z.string().trim().min(10).max(2000),
    techStack: z.string().trim().min(2).max(400),
    architecture: z.string().trim().max(2000).default(''),
    contribution: z.string().trim().max(2000).default(''),
    challenges: z.string().trim().max(2000).default(''),
    outcomes: z.string().trim().max(1500).default(''),
    githubUrl: z
      .string()
      .trim()
      .max(300)
      .refine((v) => !v || /^https?:\/\//i.test(v), 'GitHub URL must start with http:// or https://')
      .default(''),
    docNotes: z.string().trim().max(12000).default(''),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid project data.' });
  }

  const id = crypto.randomUUID();
  const now = new Date().toISOString();
  db.prepare(
    `INSERT INTO projects (id, user_id, title, description, tech_stack, architecture, contribution, challenges, outcomes, github_url, doc_notes, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    id,
    user.id,
    parsed.data.title,
    parsed.data.description,
    parsed.data.techStack,
    parsed.data.architecture,
    parsed.data.contribution,
    parsed.data.challenges,
    parsed.data.outcomes,
    parsed.data.githubUrl,
    parsed.data.docNotes,
    now
  );

  logActivity(user.id, 'project_added', 3);
  res.status(201).json({
    project: {
      id,
      ...parsed.data,
      aiQuestions: null,
      createdAt: now,
    },
  });
});

app.delete('/api/projects/:id', (req, res) => {
  const user = getRequestUser(req);
  db.prepare('DELETE FROM projects WHERE id = ? AND user_id = ?').run(req.params.id, user.id);
  res.json({ ok: true });
});

app.post('/api/projects/:id/generate-questions', upload.single('document'), async (req, res) => {
  const user = getRequestUser(req);
  const project = db
    .prepare('SELECT * FROM projects WHERE id = ? AND user_id = ?')
    .get(req.params.id, user.id) as {
    id: string;
    title: string;
    description: string;
    tech_stack: string;
    architecture: string;
    contribution: string;
    challenges: string;
    outcomes: string;
    doc_notes: string;
  } | undefined;

  if (!project) {
    return res.status(404).json({ error: 'Project not found.' });
  }

  try {
    let fileBase64: string | undefined;
    let mimeType: string | undefined;
    let extraDocText = project.doc_notes || '';

    if (req.file) {
      if (req.file.mimetype === 'application/pdf' || req.file.originalname.toLowerCase().endsWith('.pdf')) {
        fileBase64 = req.file.buffer.toString('base64');
        mimeType = 'application/pdf';
      } else {
        extraDocText = `${extraDocText}\n\n${req.file.buffer.toString('utf-8')}`.trim();
      }
    }

    const aiQuestions = await generateProjectQuestionsWithGemini({
      title: project.title,
      description: project.description,
      techStack: project.tech_stack,
      architecture: project.architecture,
      contribution: project.contribution,
      challenges: project.challenges,
      outcomes: project.outcomes,
      docNotes: extraDocText,
      fileBase64,
      mimeType,
      model: user.ai_model,
    });

    db.prepare('UPDATE projects SET ai_questions_json = ?, doc_notes = ? WHERE id = ? AND user_id = ?').run(
      JSON.stringify(aiQuestions),
      extraDocText.slice(0, 12000),
      project.id,
      user.id
    );
    logActivity(user.id, 'project_ai_questions', 4);
    res.json({ aiQuestions });
  } catch (err) {
    handleApiError(res, err, 'Failed to generate project interview questions.');
  }
});

// Resume Analyzer
app.get('/api/resumes', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT id, filename, raw_text, analysis_json, created_at FROM resumes WHERE user_id = ? ORDER BY created_at DESC LIMIT 10')
    .all(user.id) as Array<{
    id: string;
    filename: string;
    raw_text: string;
    analysis_json: string;
    created_at: string;
  }>;

  res.json({
    resumes: rows.map((r) => ({
      id: r.id,
      filename: r.filename,
      rawText: r.raw_text,
      analysis: JSON.parse(r.analysis_json),
      createdAt: r.created_at,
    })),
  });
});

app.post('/api/resumes/analyze', upload.single('resume'), async (req, res) => {
  const user = getRequestUser(req);
  const rawText = typeof req.body?.rawText === 'string' ? req.body.rawText.trim() : '';
  const targetCompany =
    typeof req.body?.targetCompany === 'string' && req.body.targetCompany.trim()
      ? req.body.targetCompany.trim()
      : user.target_company;

  if (!req.file && rawText.length < 40) {
    return res.status(400).json({ error: 'Upload a PDF/TXT resume or paste at least 40 characters of resume text.' });
  }

  try {
    let fileBase64: string | undefined;
    let mimeType: string | undefined;
    let storedText = rawText;
    let filename = 'Pasted_Resume.txt';

    if (req.file) {
      filename = req.file.originalname.replace(/[^a-zA-Z0-9._\- ]/g, '_').slice(0, 100);
      if (req.file.mimetype === 'application/pdf' || filename.toLowerCase().endsWith('.pdf')) {
        fileBase64 = req.file.buffer.toString('base64');
        mimeType = 'application/pdf';
        storedText = rawText || `[PDF Uploaded: ${filename}]`;
      } else {
        storedText = req.file.buffer.toString('utf-8').slice(0, 20000);
      }
    }

    const analysis = await analyzeResumeWithGemini({
      fileBase64,
      mimeType,
      rawText: mimeType === 'application/pdf' ? rawText : storedText,
      targetCompany,
      model: user.ai_model,
    });

    const id = crypto.randomUUID();
    const now = new Date().toISOString();
    db.prepare(
      'INSERT INTO resumes (id, user_id, filename, raw_text, analysis_json, created_at) VALUES (?, ?, ?, ?, ?, ?)'
    ).run(id, user.id, filename, storedText.slice(0, 20000), JSON.stringify(analysis), now);

    logActivity(user.id, 'resume_analyzed', 5);
    res.status(201).json({
      resume: { id, filename, rawText: storedText, analysis, createdAt: now },
    });
  } catch (err) {
    handleApiError(res, err, 'Failed to analyze resume.');
  }
});

app.delete('/api/resumes/:id', (req, res) => {
  const user = getRequestUser(req);
  db.prepare('DELETE FROM resumes WHERE id = ? AND user_id = ?').run(req.params.id, user.id);
  res.json({ ok: true });
});

// AI Technical Interviewer
app.get('/api/interviews', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT * FROM interview_sessions WHERE user_id = ? ORDER BY created_at DESC LIMIT 30')
    .all(user.id) as Array<{
    id: string;
    mode: string;
    section: string;
    company: string;
    difficulty: string;
    turns_json: string;
    overall_score: number | null;
    status: string;
    summary_json: string | null;
    created_at: string;
  }>;

  res.json({
    sessions: rows.map((r) => ({
      id: r.id,
      mode: r.mode,
      section: r.section,
      company: r.company,
      difficulty: r.difficulty,
      turns: JSON.parse(r.turns_json || '[]'),
      overallScore: r.overall_score,
      status: r.status,
      summary: r.summary_json ? JSON.parse(r.summary_json) : null,
      createdAt: r.created_at,
    })),
  });
});

app.post('/api/interviews/start', async (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    mode: z.enum(['technical', 'hr', 'project', 'final-sim']).default('technical'),
    section: z.string().min(2).max(80),
    company: z.string().min(2).max(60),
    difficulty: z.enum(['Easy', 'Medium', 'Hard']).default('Medium'),
    contextSummary: z.string().max(4000).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid interview start parameters.' });
  }

  try {
    let contextSummary = parsed.data.contextSummary || '';
    if (!contextSummary && (parsed.data.section === 'Projects' || parsed.data.section === 'Resume')) {
      const latestResume = db
        .prepare('SELECT analysis_json FROM resumes WHERE user_id = ? ORDER BY created_at DESC LIMIT 1')
        .get(user.id) as { analysis_json: string } | undefined;
      const latestProjects = db
        .prepare('SELECT title, tech_stack, description FROM projects WHERE user_id = ? ORDER BY created_at DESC LIMIT 2')
        .all(user.id) as Array<{ title: string; tech_stack: string; description: string }>;
      const pieces: string[] = [];
      if (latestProjects.length > 0) {
        pieces.push(`Projects: ${latestProjects.map((p) => `${p.title} (${p.tech_stack}): ${p.description.slice(0, 200)}`).join(' | ')}`);
      }
      if (latestResume) {
        const a = JSON.parse(latestResume.analysis_json);
        pieces.push(`Resume Summary: ${a.candidateSummary || ''}`);
      }
      contextSummary = pieces.join('\n');
    }

    const first = await generateFirstInterviewQuestion({
      section: parsed.data.section,
      company: parsed.data.company,
      difficulty: parsed.data.difficulty,
      contextSummary,
      model: user.ai_model,
    });

    const id = crypto.randomUUID();
    const now = new Date().toISOString();
    const turns = [
      {
        questionNumber: 1,
        question: first.question,
        topic: first.topic || parsed.data.section,
        difficulty: parsed.data.difficulty,
      },
    ];

    db.prepare(
      `INSERT INTO interview_sessions (id, user_id, mode, section, company, difficulty, turns_json, status, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'in_progress', ?, ?)`
    ).run(id, user.id, parsed.data.mode, parsed.data.section, parsed.data.company, parsed.data.difficulty, JSON.stringify(turns), now, now);

    res.status(201).json({
      session: {
        id,
        mode: parsed.data.mode,
        section: parsed.data.section,
        company: parsed.data.company,
        difficulty: parsed.data.difficulty,
        turns,
        overallScore: null,
        status: 'in_progress',
        summary: null,
        createdAt: now,
      },
      greeting: first.interviewerGreeting,
    });
  } catch (err) {
    handleApiError(res, err, 'Failed to start AI interview session.');
  }
});

app.post('/api/interviews/:id/answer', async (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({ answer: z.string().trim().min(3).max(5000) });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Please write a complete answer (at least 3 characters).' });
  }

  const row = db
    .prepare('SELECT * FROM interview_sessions WHERE id = ? AND user_id = ?')
    .get(req.params.id, user.id) as {
    id: string;
    section: string;
    company: string;
    difficulty: string;
    turns_json: string;
    status: string;
  } | undefined;

  if (!row) {
    return res.status(404).json({ error: 'Interview session not found.' });
  }
  if (row.status === 'completed') {
    return res.status(400).json({ error: 'This interview session is already completed.' });
  }

  const turns = JSON.parse(row.turns_json || '[]') as Array<{
    questionNumber: number;
    question: string;
    topic: string;
    difficulty: 'Easy' | 'Medium' | 'Hard';
    userAnswer?: string;
    evaluation?: Record<string, unknown>;
  }>;

  const activeTurn = turns[turns.length - 1];
  if (!activeTurn) {
    return res.status(400).json({ error: 'No active question found.' });
  }

  try {
    const evalResult = await evaluateInterviewAnswer({
      section: row.section,
      company: row.company,
      currentDifficulty: activeTurn.difficulty,
      question: activeTurn.question,
      userAnswer: parsed.data.answer,
      previousTopics: turns.map((t) => t.topic),
      questionNumber: activeTurn.questionNumber,
      model: user.ai_model,
    });

    activeTurn.userAnswer = parsed.data.answer;
    activeTurn.evaluation = evalResult;

    // Adaptive difficulty
    const levels: Array<'Easy' | 'Medium' | 'Hard'> = ['Easy', 'Medium', 'Hard'];
    const curIdx = levels.indexOf(activeTurn.difficulty);
    let nextIdx = curIdx === -1 ? 1 : curIdx;
    if (evalResult.difficultyAdjustment === 'increase' && nextIdx < 2) nextIdx++;
    if (evalResult.difficultyAdjustment === 'decrease' && nextIdx > 0) nextIdx--;
    const nextDifficulty = levels[nextIdx];

    if (turns.length < 6 && evalResult.followUpQuestion) {
      turns.push({
        questionNumber: turns.length + 1,
        question: evalResult.followUpQuestion,
        topic: evalResult.followUpTopic || row.section,
        difficulty: nextDifficulty,
      });
    }

    const scoredTurns = turns.filter((t) => t.evaluation && typeof t.evaluation.score === 'number');
    const avgScore =
      scoredTurns.length > 0
        ? Math.round((scoredTurns.reduce((s, t) => s + Number(t.evaluation?.score || 0), 0) / scoredTurns.length) * 10) / 10
        : null;

    if (Number(evalResult.score) < 6) {
      upsertRevisionItem(
        user.id,
        'topic',
        `interview:${row.section}:${activeTurn.topic}`,
        row.section,
        activeTurn.topic,
        `Scored ${evalResult.score}/10 in AI Interview: ${(evalResult.missingConcepts || []).slice(0, 2).join(', ') || 'Needs deeper explanation'}`
      );
    }

    db.prepare('UPDATE interview_sessions SET turns_json = ?, overall_score = ?, updated_at = ? WHERE id = ?').run(
      JSON.stringify(turns),
      avgScore,
      new Date().toISOString(),
      row.id
    );
    logActivity(user.id, 'interview_turn', 3);

    res.json({ evaluation: evalResult, turns, overallScore: avgScore });
  } catch (err) {
    handleApiError(res, err, 'Failed to evaluate interview answer.');
  }
});

app.post('/api/interviews/:id/finish', async (req, res) => {
  const user = getRequestUser(req);
  const row = db
    .prepare('SELECT * FROM interview_sessions WHERE id = ? AND user_id = ?')
    .get(req.params.id, user.id) as {
    id: string;
    section: string;
    company: string;
    turns_json: string;
    overall_score: number | null;
  } | undefined;

  if (!row) {
    return res.status(404).json({ error: 'Interview session not found.' });
  }

  const turns = JSON.parse(row.turns_json || '[]') as Array<{
    question: string;
    userAnswer?: string;
    evaluation?: { score?: number; missingConcepts?: string[] };
  }>;
  const answered = turns.filter((t) => t.userAnswer);
  if (answered.length === 0) {
    return res.status(400).json({ error: 'Answer at least one question before generating a final report.' });
  }

  try {
    const summary = await generateInterviewSummary({
      section: row.section,
      company: row.company,
      turns: answered.map((t) => ({
        question: t.question,
        userAnswer: t.userAnswer,
        score: t.evaluation?.score,
        missingConcepts: t.evaluation?.missingConcepts,
      })),
      model: user.ai_model,
    });

    const finalScore =
      typeof summary.overallScore === 'number' ? summary.overallScore : row.overall_score ?? 0;

    db.prepare(
      `UPDATE interview_sessions SET status = 'completed', overall_score = ?, summary_json = ?, updated_at = ? WHERE id = ?`
    ).run(finalScore, JSON.stringify(summary), new Date().toISOString(), row.id);
    logActivity(user.id, 'interview_completed', 8);

    res.json({ summary, overallScore: finalScore });
  } catch (err) {
    handleApiError(res, err, 'Failed to generate interview summary.');
  }
});

// HR & Behavioral STAR evaluator
app.post('/api/hr/evaluate', async (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({
    question: z.string().min(5).max(500),
    answer: z.string().trim().min(15).max(5000),
    targetCompany: z.string().max(60).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Write at least 15 characters for a meaningful STAR evaluation.' });
  }

  try {
    const evaluation = await evaluateHRAnswer({
      question: parsed.data.question,
      answer: parsed.data.answer,
      targetCompany: parsed.data.targetCompany || user.target_company,
      model: user.ai_model,
    });
    logActivity(user.id, 'hr_practice', 4);
    res.json({ evaluation });
  } catch (err) {
    handleApiError(res, err, 'Failed to evaluate HR answer.');
  }
});

// Revision Engine
app.get('/api/revision', (req, res) => {
  const user = getRequestUser(req);
  const rows = db
    .prepare('SELECT * FROM revision_queue WHERE user_id = ? ORDER BY mastery_level ASC, mistake_count DESC, updated_at DESC LIMIT 200')
    .all(user.id) as Array<{
    id: string;
    item_type: string;
    item_id: string;
    subject: string;
    topic: string;
    reason: string;
    mastery_level: number;
    next_review_at: string;
    mistake_count: number;
    updated_at: string;
  }>;

  res.json({
    items: rows.map((r) => ({
      id: r.id,
      itemType: r.item_type,
      itemId: r.item_id,
      subject: r.subject,
      topic: r.topic,
      reason: r.reason,
      masteryLevel: r.mastery_level,
      nextReviewAt: r.next_review_at,
      mistakeCount: r.mistake_count,
      updatedAt: r.updated_at,
    })),
  });
});

app.post('/api/revision/:id/review', (req, res) => {
  const user = getRequestUser(req);
  const schema = z.object({ outcome: z.enum(['mastered', 'review_again']) });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid review outcome.' });
  }
  const existing = db
    .prepare('SELECT id, mastery_level FROM revision_queue WHERE id = ? AND user_id = ?')
    .get(req.params.id, user.id) as { id: string; mastery_level: number } | undefined;
  if (!existing) {
    return res.status(404).json({ error: 'Revision item not found.' });
  }

  const now = new Date();
  const nextLevel = parsed.data.outcome === 'mastered' ? Math.min(3, existing.mastery_level + 1) : 0;
  // Spaced repetition intervals: 12h, 24h, 72h, 168h
  const hoursByLevel = [12, 24, 72, 168];
  const nextReview = new Date(now.getTime() + hoursByLevel[nextLevel] * 3600 * 1000).toISOString();

  db.prepare('UPDATE revision_queue SET mastery_level = ?, next_review_at = ?, updated_at = ? WHERE id = ?').run(
    nextLevel,
    nextReview,
    now.toISOString(),
    existing.id
  );
  logActivity(user.id, 'revision_review', 2);
  res.json({ ok: true, masteryLevel: nextLevel, nextReviewAt: nextReview });
});

app.post('/api/revision/ai-plan', async (req, res) => {
  const user = getRequestUser(req);
  try {
    const startMs = new Date(`${user.start_date}T00:00:00Z`).getTime();
    const todayMs = new Date(`${new Date().toISOString().slice(0, 10)}T00:00:00Z`).getTime();
    const currentDay = Math.min(15, Math.max(1, Math.floor((todayMs - startMs) / 86400000) + 1));

    const topicRows = db
      .prepare('SELECT topic, subject, COUNT(*) as attempts, SUM(is_correct) as correct FROM mcq_attempts WHERE user_id = ? GROUP BY subject, topic')
      .all(user.id) as { topic: string; subject: string; attempts: number; correct: number }[];

    const weakTopics = topicRows
      .map((r) => ({
        topic: r.topic,
        subject: r.subject,
        attempts: r.attempts,
        accuracy: r.attempts > 0 ? Math.round(((r.correct || 0) / r.attempts) * 100) : 0,
      }))
      .sort((a, b) => a.accuracy - b.accuracy)
      .slice(0, 6);

    const mcqAgg = db
      .prepare('SELECT COUNT(*) as total, SUM(is_correct) as correct FROM mcq_attempts WHERE user_id = ?')
      .get(user.id) as { total: number; correct: number | null };
    const mcqAccuracy = mcqAgg.total > 0 ? Math.round(((mcqAgg.correct || 0) / mcqAgg.total) * 100) : 0;

    const codingSolvedRow = db
      .prepare("SELECT COUNT(DISTINCT problem_id) as solved FROM coding_attempts WHERE user_id = ? AND status = 'Accepted'")
      .get(user.id) as { solved: number };

    const plan = await generateStudyRecommendation({
      weakTopics,
      currentDay,
      targetCompany: user.target_company,
      codingSolved: codingSolvedRow.solved || 0,
      mcqAccuracy,
      model: user.ai_model,
    });

    res.json({ plan });
  } catch (err) {
    handleApiError(res, err, 'Failed to generate AI study recommendation.');
  }
});

// Error handler for multer & JSON parsing
app.use((err: unknown, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
  const message = err instanceof Error ? err.message : 'Server error';
  res.status(400).json({ error: message });
});

// Serve Vite in dev or dist in production
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PlacementPro AI running on http://localhost:${PORT}`);
  });
}

startServer();
