/** The language of the website, Chinese or English. It is fixed for the life of a page: switching stores the choice and loads
 *  the page again, so every text, also those that modules compute when they are loaded, is in one language.
 *  The Chinese and the English version say exactly the same: every text is written as a pair, t('首页', 'Home'). */
export type Lang = 'zh' | 'en'

const stored = typeof localStorage === 'undefined' ? null : localStorage.getItem('lang')
export const lang: Lang = stored === 'en' ? 'en' : 'zh'

/** The value for the language of the page: a text, a node or a whole dictionary. */
export const t = <T,>(zh: T, en: T): T => (lang === 'en' ? en : zh)

export function switchLanguage() {
  localStorage.setItem('lang', lang === 'en' ? 'zh' : 'en')
  location.reload()
}

if (typeof document !== 'undefined') document.documentElement.lang = t('zh-CN', 'en')
