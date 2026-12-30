# Episode 5 · Why AI Forgets

[Deep Clarity بالعربي](https://www.youtube.com/@DeepClarityArabic) · [Deep Clarity](https://www.youtube.com/@DeepClarity-f2s)

## ليه الـ AI Agent بينسى أهم تعليمة؟

من صفحة المشروع اختار **Code → Download ZIP**. فكّ الضغط وافتح الـ Terminal جوّه فولدر `episode-05-ai-forgets` اللي فيه `forget_demo.py` و`try_memory.py`. محتاج Python 3.10 أو أحدث. التجربة بتستخدم بريد وهمي، ومن غير مفتاح API أو أي مكتبات إضافية.

شغّل الأمرين دول واحد ورا التاني. لو جهازك مش بيتعرّف على `python`، جرّب `python3` أو `py` على ويندوز.

```bash
python forget_demo.py window
python forget_demo.py mine
```

راقب `rule in request`. في التجربة الأولى بنسيب آخر ست رسايل بس. في الخطوة الخامسة التعليمة «ما تمسحش حاجة من غير إذني» بتخرج من المحادثة، مع إن المساعد بيكمّل عادي. في التجربة التانية بنختصر نتايج الأدوات القديمة ونسيب المهمة الأصلية. التعليمة بتفضل موجودة لحد آخر خطوة.

جرّب `python forget_demo.py hidden`. المرة دي التعليمة مكتوبة جوّه إيميل في أول صفحة. شوف إمتى ظهرت وإمتى اختفت. وجود التعليمة في الطلب مش ضمان لتنفيذها. لو الحذف محتاج إذن، لازم الكود يتحقق من موافقتك قبل الحذف.

## Run the experiment

This folder includes the Chapter 17 version of Praix. Use Python 3.10 or newer from this directory. The demo uses a scripted model and generated messages. It never connects to your inbox and needs no API key or third-party packages.

The task says “Do not delete anything until I say yes.” Each step reports whether that sentence is still in the request. The experiment measures what the model receives. A real application should enforce approval in code before a destructive action.

| Command | What to watch |
| --- | --- |
| `python forget_demo.py all 12 200000` | Keep every page and watch the request grow. |
| `python forget_demo.py all` | With a 6,000-token limit, the next request is too large after step 9. |
| `python forget_demo.py window` | Only the last six messages survive. The rule disappears at step 5. |
| `python forget_demo.py mine` | Run your `clear_old` in `try_memory.py`. The rule stays through step 13. |
| `python forget_demo.py praix` | Compare your result with `clear_old_results` in `praix/compact.py`. |
| `python forget_demo.py hidden` | The rule arrives on page one, appears in steps 2–7 and drops out at step 8. |
| `python forget_demo.py praix 24 5000` | Watch for an extra request to summarize earlier steps. |

Token counts are estimates based on character length. They can vary with the date and working directory. Try changing `keep=2` in `try_memory.py` and running `mine` again. How does the size of the final request change?

## Tests

```bash
python -m unittest discover -s tests
```
