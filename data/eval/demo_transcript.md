# Demo transcript

## 1. Law & public services

**User:** რა დოკუმენტებია საჭირო სრულწლოვანი პირის სამგზავრო პასპორტის მისაღებად?
**Assistant** [law, 129s]: სრულწლოვანი პირის სამგზავრო პასპორტის მისაღებად საჭირო დოკუმენტები არის: ბინადრობის მოწმობა, ბიომეტრული ფოტოსურათი და მომსახურეობის საფასურის გადახდის დამადასტურებელი საბანკო ქვითარი.
  - [1] Public Service Hall: სრულწლოვანი პირისათვის სამგზავრო პასპორტის მისაღებად წარსადგენი დოკუმენტები? (score 0.82)
  - [2] Public Service Hall: სრულწლოვანი პირის პასპორტის მისაღებად წარსადგენი დოკუმენტები (score 0.74)
  - [3] Public Service Hall: რა ასაკიდან გაიცემა სამგზავრო დოკუმენტი? (score 0.7)
  - [4] Public Service Hall: რა ასაკიდან გაიცემა სამგზავრო პასპორტი? (score 0.69)
  Verification: ✅0.89

## 2. Immigration + human in the loop + memory follow-up

**User:** How do I get a residence permit in Georgia?
**Assistant asks (human in the loop):** On what basis do you want to live in Georgia: work, study, family, investment or property?
**User:** For work, I got a job offer in Tbilisi.
**Assistant** [immigration, 30s]: To obtain a work residence permit in Georgia, you need to apply to the Agency in person or through an authorised representative. You must submit the documents determined by an ordinance of the Government of Georgia.
  - [1] Law on the Legal Status of Aliens, Article 15 (score 0.72)
  - [2] Law on the Legal Status of Aliens, Article 17 (score 0.66)
  - [3] Law on the Legal Status of Aliens, Article 14 (score 0.65)
  - [4] Law on the Legal Status of Aliens, Article 15 (score 0.64)
  Verification: ✅0.8 🟡0.64

**User:** How long is it valid?
**Assistant** [immigration, 32s]: The validity period of a temporary residence permit provided for by paragraph 1(h) of Article 16 may be prolonged by 3 years at a time, up to not more than 12 years.
  - [1] Law on the Legal Status of Aliens, Article 16 (score 0.72)
  - [2] Law on the Legal Status of Aliens, Article 15 (score 0.72)
  - [3] Law on the Legal Status of Aliens, Article 16 (score 0.72)
  - [4] Law on the Legal Status of Aliens, Article 16 (score 0.69)
  Verification: ✅0.81

## 3. Grants

**User:** რა დაფინანსება არსებობს ტექნოლოგიური სტარტაპებისთვის?
**Assistant** [grants, 138s]: III ფაზაში ტექნოლოგიური სტარტაპებისთვის სააგენტოსგან მიიღება 150,000 ლარის ოდენობის გრანტი. მე-8 მუხლის შესაბამისად პროგრამის მოქმედების განმავლობაში ჯამურად არაუმეტეს 40 მილიონი ლარის ოდენობით საგრანტო დაფინანსება ხდება.
  - [1] ინოვაციური სტარტაპების აქსელერაციის პროგრამა (score 0.67)
  - [2] GITA: ინოვაციური სტარტაპების აქსელერაციის პროგრამა, მუხლი 3 (score 0.64)
  - [3] ინოვაციური სტარტაპების აქსელერაციის პროგრამა (score 0.63)
  - [4] ინოვაციური სტარტაპების აქსელერაციის პროგრამა (score 0.62)
  Verification: ✅0.73 ✅0.73

## 4. Rental contract checker (tool calling)

**User:** Please check my lease contract for risky clauses.
**Assistant** [rental, 83s]: ამის შესახებ ინფორმაცია არ მაქვს. გთხოვთ, მიმართოთ სპეციალისტს.
  - [1] Civil Code, Article 561 (score 0.66)
  - [2] Civil Code, Article 573 (score 0.65)
  - [3] Civil Code, Article 536 (score 0.6)
  - [4] სამოქალაქო კოდექსი, მუხლი 537 (score 0.59)
  Verification: ❌0.4 ❌0.46
  Flags found: 5

## 5. Question the documents don't cover

**User:** What is the speed limit on Georgian highways?
**Assistant** [immigration, 2s]: I don't have information about this in my documents. Please consult a specialist.

## 6. Memory after restart
Thread t2 reloaded from SQLite with 4 messages.

## 7. Life-situation navigator
**User:** I'm a foreigner moving to Tbilisi, I want to open an IT company and rent a flat

### immigration — I'm a foreigner moving to Tbilisi
I don't have information about this in my documents. Please consult a specialist.
  - [1] Law on the Legal Status of Aliens, Article 64
  - [2] Law on the Legal Status of Aliens, Article 64
  - [3] Law on the Legal Status of Aliens, Article 4
  - [4] Law on the Legal Status of Aliens, Article 64

### law — I want to open an IT company
I don't have information about this in my documents. Please consult a specialist.

### rental — rent a flat
I don't have information about this in my documents. Please consult a specialist.

(navigator total 26s, 3 sections)

## 8. Lease risk report
5 risky clauses -> data/eval/demo_report.html