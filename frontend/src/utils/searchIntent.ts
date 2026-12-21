export function isAttendanceQuery(text: string): boolean {
  return /几点.{0,4}(?:上班|来|到)|到岗|最早.{0,6}出现|最后一次.{0,6}出现|几点下班/.test(text);
}
