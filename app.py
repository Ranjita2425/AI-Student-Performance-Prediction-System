from pathlib import Path
import sqlite3, hashlib, secrets, io
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DB=ROOT/'data'/'school.db'
CSV=ROOT/'data'/'students.csv'
FEATURES=['Previous_CGPA','Current_CGPA','Attendance','Assignment_Average','Internal_Assessment','Backlogs','Hours_Studied','Sleep_Hours','Tutoring_Sessions','Previous_Scores']
SUBJECTS=['Python Programming','DBMS','Data Structures','Computer Networks','Artificial Intelligence & ML']
SUBJECT_COLS={'Python Programming':'Python_Programming','DBMS':'DBMS','Data Structures':'Data_Structures','Computer Networks':'Computer_Networks','Artificial Intelligence & ML':'AI_ML'}

def conn():
    c=sqlite3.connect(DB,check_same_thread=False); c.row_factory=sqlite3.Row; return c

def init_db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    with conn() as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, display_name TEXT NOT NULL DEFAULT '', must_change_password INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS assignments(id INTEGER PRIMARY KEY, teacher_id INTEGER NOT NULL, section TEXT NOT NULL, subject TEXT NOT NULL, UNIQUE(teacher_id,section,subject));
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, username TEXT, action TEXT, detail TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);''')
        # Migrate databases created by earlier versions without losing existing users.
        columns = {r['name'] for r in c.execute('PRAGMA table_info(users)').fetchall()}
        if 'display_name' not in columns:
            c.execute("ALTER TABLE users ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
        if 'must_change_password' not in columns:
            c.execute('ALTER TABLE users ADD COLUMN must_change_password INTEGER NOT NULL DEFAULT 0')
        # Fictional demo accounts use an ID as username and the matching name as the
        # initial password. They must change it immediately after first sign-in.
        demo_teachers = [
            ('TCH001', 'Ananya Rao', 'CSE-A', 'Python Programming'),
            ('TCH002', 'Rahul Sharma', 'CSE-B', 'DBMS'),
            ('TCH003', 'Priya Nair', 'CSE-C', 'Data Structures'),
            ('TCH004', 'Arjun Reddy', 'CSE-D', 'Computer Networks'),
            ('TCH005', 'Sneha Kulkarni', 'CSE-A', 'Artificial Intelligence & ML'),
        ]
        existing = c.execute("SELECT COUNT(*) FROM users WHERE role='teacher'").fetchone()[0]
        if existing == 0:
            for teacher_id, full_name, section, subject in demo_teachers:
                c.execute("INSERT OR IGNORE INTO users(username,password_hash,role,active,display_name,must_change_password) VALUES(?,?,'teacher',1,?,1)", (teacher_id, pw_hash(full_name), full_name))
                teacher = c.execute('SELECT id FROM users WHERE username=?', (teacher_id,)).fetchone()
                if teacher:
                    c.execute('INSERT OR IGNORE INTO assignments(teacher_id,section,subject) VALUES(?,?,?)', (teacher['id'], section, subject))

def pw_hash(p,salt=None):
    salt=salt or secrets.token_hex(16); digest=hashlib.pbkdf2_hmac('sha256',p.encode(),salt.encode(),240000).hex(); return salt+'$'+digest

def verify(p,stored):
    try: salt,digest=stored.split('$',1); return secrets.compare_digest(pw_hash(p,salt).split('$',1)[1],digest)
    except Exception:return False

def log(user,action,detail=''):
    with conn() as c:c.execute('INSERT INTO audit(username,action,detail) VALUES(?,?,?)',(user,action,detail))

def make_data(n=800):
    rng=np.random.default_rng(42); out=[]
    for i in range(n):
        prev=round(float(np.clip(rng.normal(7.1,1),4,10)),2); cur=round(float(np.clip(prev+rng.normal(.1,.6),4,10)),2); att=int(np.clip(rng.normal(79,12),30,100)); ass=float(np.clip(rng.normal(70+(cur-7)*3,14),10,100)); internal=float(np.clip(rng.normal(68+(cur-7)*3,15),10,100)); back=int(np.clip(rng.poisson(max(.15,(7.5-cur)*.4)),0,6)); hours=float(np.clip(rng.normal(2.5,.9),0,8)); sleep=float(np.clip(rng.normal(7,1),3,10)); tut=int(rng.poisson(1)); prevs=float(np.clip(rng.normal(68+(prev-7)*4,10),20,100)); score=float(np.clip(cur*4+prev*1.2+att*.1+ass*.12+internal*.1+prevs*.08+hours+sleep*.3-tut*.5-back*2+rng.normal(0,5),20,100))
        out.append({'Roll_Number':f'PU{2024+i%2}{i+1:04d}','Student_Name':f'Student {i+1}','Section':['CSE-A','CSE-B','CSE-C','CSE-D'][i%4],'Previous_CGPA':prev,'Current_CGPA':cur,'Attendance':att,'Assignment_Average':round(ass,1),'Internal_Assessment':round(internal,1),'Backlogs':back,'Hours_Studied':round(hours,1),'Sleep_Hours':round(sleep,1),'Tutoring_Sessions':tut,'Previous_Scores':round(prevs,1),'Python_Programming':round(float(np.clip(rng.normal(ass,12),0,100)),1),'DBMS':round(float(np.clip(rng.normal(ass,12),0,100)),1),'Data_Structures':round(float(np.clip(rng.normal(ass,12),0,100)),1),'Computer_Networks':round(float(np.clip(rng.normal(ass,12),0,100)),1),'AI_ML':round(float(np.clip(rng.normal(ass,12),0,100)),1),'Exam_Score':score})
    return pd.DataFrame(out)

def load_data():
    if not CSV.exists():
        # use synthetic demo data, never treat the public benchmark CSV as institution records
        df=make_data(); df.to_csv(CSV,index=False)
    df=pd.read_csv(CSV)
    for col in FEATURES+['Exam_Score']:
        if col not in df: df[col]=df['Assignment_Average'] if col in SUBJECT_COLS.values() else (70 if col=='Exam_Score' else 0)
    for sub,col in SUBJECT_COLS.items():
        if col not in df: df[col]=df['Assignment_Average']
    if 'Section' not in df: df['Section']='Unassigned'
    if 'Roll_Number' not in df: df['Roll_Number']=[f'PU{i+1:05d}' for i in range(len(df))]
    if 'Student_Name' not in df: df['Student_Name']=[f'Student {i+1}' for i in range(len(df))]
    return df

@st.cache_resource
def fit_model(data):
    X=data[FEATURES].apply(pd.to_numeric,errors='coerce').fillna(data[FEATURES].median()); y=pd.to_numeric(data['Exam_Score'],errors='coerce').fillna(data['Exam_Score'].median())
    xtr,xt, ytr,yt=train_test_split(X,y,test_size=.2,random_state=42); m=RandomForestRegressor(n_estimators=140,min_samples_leaf=2,random_state=42,n_jobs=-1); m.fit(xtr,ytr); p=m.predict(xt)
    return m,{'MAE':mean_absolute_error(yt,p),'RMSE':mean_squared_error(yt,p)**.5,'R²':r2_score(yt,p)}

def risk(score,att,cgpa,back):
    if score<55 or att<60 or cgpa<5.5 or back>=3:return 'High Risk'
    if score<70 or att<75 or cgpa<6.5 or back>=1:return 'Medium Risk'
    return 'Low Risk'

def score_df(df,model):
    x=df[FEATURES].apply(pd.to_numeric,errors='coerce').fillna(df[FEATURES].median()); out=df.copy(); out['Predicted_Score']=np.clip(model.predict(x),0,100); out['Risk_Level']=out.apply(lambda r:risk(r.Predicted_Score,r.Attendance,r.Current_CGPA,r.Backlogs),axis=1); return out

def allowed_sections(user_id):
    with conn() as c:return [r['section'] for r in c.execute('SELECT DISTINCT section FROM assignments WHERE teacher_id=?',(user_id,)).fetchall()]

def assignments(user_id):
    with conn() as c:return pd.read_sql_query('SELECT section,subject FROM assignments WHERE teacher_id=? ORDER BY section,subject',c,params=(user_id,))

init_db(); st.set_page_config(page_title='Student Performance Intelligence',page_icon='🎓',layout='wide')
df=load_data(); model,metrics=fit_model(df); scored=score_df(df,model)
# Simple branded landing page: select a portal before entering credentials.

st.markdown('''<style>
.block-container {
    max-width: 1120px;
    padding-top: 3.5rem !important;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    padding: 0.75rem 0.5rem 1rem;
    overflow: visible !important;
}

[data-testid="stMetricLabel"] {
    min-height: 2rem;
    line-height: 1.5;
    overflow: visible !important;
    white-space: normal;
}

[data-testid="stMetricValue"] {
    line-height: 1.3;
    overflow: visible !important;
}

.hero {
    padding: 2rem 1.5rem;
    border-radius: 22px;
    background: linear-gradient(135deg,#102a43,#176b87);
    color: white;
    text-align: center;
    margin-bottom: 1.25rem;
}

.hero-logo {
    font-size: 3.2rem;
    line-height: 1.2;
}

.hero h1 {
    color: white;
    margin: .5rem 0;
}

.hero p {
    color: #e6f4f8;
    font-size: 1.05rem;
    margin: 0;
}
</style>''', unsafe_allow_html=True)

with conn() as c: admins=c.execute("SELECT COUNT(*) n FROM users WHERE role='admin'").fetchone()['n']
if 'user' not in st.session_state: st.session_state.user=None
if not admins:
    st.markdown('<div class="hero"><div class="hero-logo">🎓</div><h1>Student Performance Intelligence</h1><p>Academic insights • Early support • Better outcomes</p></div>',unsafe_allow_html=True)
    st.info('First-time setup: create the administrator account before adding teachers.')
    with st.form('setup_admin'):
        u=st.text_input('Admin ID / username'); p=st.text_input('Create admin password',type='password'); p2=st.text_input('Confirm password',type='password'); go=st.form_submit_button('Create administrator')
    if go:
        if len(u.strip())<3 or len(p)<12: st.error('Admin username must be 3+ characters and password at least 12 characters.')
        elif p!=p2: st.error('Passwords do not match.')
        else:
            try:
                with conn() as c:c.execute("INSERT INTO users(username,password_hash,role,display_name,must_change_password) VALUES(?,?,'admin',?,0)",(u.strip(),pw_hash(p),u.strip()))
                st.success('Administrator created. Sign in below.'); st.rerun()
            except sqlite3.IntegrityError: st.error('Admin ID already exists.')
    st.stop()
if not st.session_state.user:
    st.markdown('<div class="hero"><div class="hero-logo">🎓</div><h1>AI-Based Student Performance System</h1><p>One place for student progress, teacher insights, and academic support</p></div>',unsafe_allow_html=True)
    st.subheader('Welcome — choose your portal')
    role=st.radio('Login portal',['Student','Teacher','Admin'],horizontal=True)
    with st.form('login'):
        if role=='Student':
            u=st.text_input('Student ID / roll number',placeholder='e.g. PU20240001')
            p=st.text_input('Password (your full name for first login)',type='password')
        elif role=='Teacher':
            u=st.text_input('Teacher ID',placeholder='e.g. TCH001')
            p=st.text_input('Password (your full name for first login)',type='password')
        else:
            u=st.text_input('Admin ID / username'); p=st.text_input('Password',type='password')
        go=st.form_submit_button('Sign in',use_container_width=True)
    if go:
        identifier=u.strip()
        user=None
        with conn() as c:
            if role=='Student':
                matches=df[(df.Roll_Number.astype(str).str.casefold()==identifier.casefold()) & (df.Student_Name.astype(str).str.casefold()==p.strip().casefold())]
                existing=c.execute("SELECT * FROM users WHERE username=? AND role='student' AND active=1",(identifier,)).fetchone()
                if existing:
                    if verify(p,existing['password_hash']): user=existing
                elif not matches.empty:
                    # First login only: ID + full name provisions an account and forces password change.
                    full_name=str(matches.iloc[0]['Student_Name'])
                    c.execute("INSERT OR IGNORE INTO users(username,password_hash,role,active,display_name,must_change_password) VALUES(?,?,'student',1,?,1)",(identifier,pw_hash(full_name),full_name))
                    user=c.execute("SELECT * FROM users WHERE username=? AND role='student' AND active=1",(identifier,)).fetchone()
            else:
                found=c.execute('SELECT * FROM users WHERE username=? AND active=1 AND role=?',(identifier,role.lower())).fetchone()
                if found and verify(p,found['password_hash']): user=found
        if user:
            st.session_state.user=dict(user); log(identifier,'login',role.lower()); st.rerun()
        else: st.error('Invalid ID or password. For first student login, use the roll number and the exact full name recorded in the student dataset.')
    
    st.stop()
user=st.session_state.user

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101827, #1e3553);
}

[data-testid="stSidebar"] p {
    color: #e2e8f0;
}

[data-testid="stSidebar"] button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stSidebar"] button:hover {
    border: 1px solid #60a5fa;
    color: #60a5fa;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #1e3049;
    border: 1px solid #344b68;
    border-radius: 10px;
    padding: 10px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #304968;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.write(f"Signed in: **{user['username']}** · {user['role'].title()}")
    if st.button('Log out'): log(user['username'],'logout'); st.session_state.user=None; st.rerun()
    pages={'admin':['Admin dashboard','Manage teachers','Student records','Audit log','Change password'],'teacher':['Teacher overview','My assigned students','Update marks & attendance','Upload Excel','Student performance','Explainable AI','What-if analysis','Change password'],'student':['My performance','What-if analysis','Explainable AI','Change password']}
    page=st.radio('Navigation',pages.get(user['role'],pages['student']))

if page=='Change password':
    st.subheader('Change your password')
    st.caption('Choose a private password. Do not keep your full name as the password.')
    with st.form('change_password'):
        old=st.text_input('Current password',type='password')
        new=st.text_input('New password (at least 12 characters)',type='password')
        confirm=st.text_input('Confirm new password',type='password')
        save=st.form_submit_button('Update password')
    if save:
        with conn() as c: current=c.execute('SELECT * FROM users WHERE id=?',(user['id'],)).fetchone()
        if not current or not verify(old,current['password_hash']): st.error('Current password is incorrect.')
        elif len(new)<12: st.error('New password must contain at least 12 characters.')
        elif new!=confirm: st.error('New passwords do not match.')
        elif new==old: st.error('Choose a different password.')
        else:
            with conn() as c:c.execute('UPDATE users SET password_hash=?,must_change_password=0 WHERE id=?',(pw_hash(new),user['id']))
            log(user['username'],'change_password','Password changed'); st.session_state.user['must_change_password']=0; st.success('Password updated successfully.')
    st.stop()

if user.get('must_change_password'):
    st.warning('For your security, change your temporary password before using the dashboard.')
    st.session_state._force_change=True
    st.stop()

if user['role']=='admin':
    if page=='Admin dashboard':
        with conn() as c:
            teachers=c.execute("SELECT COUNT(*) n FROM users WHERE role='teacher' AND active=1").fetchone()['n']; ass=c.execute('SELECT COUNT(*) n FROM assignments').fetchone()['n']
        a,b,d,e=st.columns(4); a.metric('Student records',len(df)); b.metric('Active teachers',teachers); d.metric('Teaching assignments',ass); e.metric('High-risk students',int((scored.Risk_Level=='High Risk').sum()))
        st.subheader('Class risk distribution'); st.bar_chart(scored.Risk_Level.value_counts()); st.subheader('Section summary'); st.dataframe(scored.groupby('Section').agg(Students=('Roll_Number','count'),Avg_CGPA=('Current_CGPA','mean'),Avg_Attendance=('Attendance','mean'),High_Risk=('Risk_Level',lambda x:(x=='High Risk').sum())).round(2),use_container_width=True)
    elif page=='Manage teachers':
        st.subheader('Add teacher account')
        st.caption('Create a teacher ID and full name. The full name is the temporary first-login password; teachers must change it immediately. This bootstrap method is for a controlled demo only.')
        with st.form('add_teacher'):
            u=st.text_input('Teacher ID (unique)'); full_name=st.text_input('Teacher full name'); section=st.selectbox('Assign section',sorted(df.Section.astype(str).unique())); subject=st.selectbox('Assign subject',SUBJECTS); go=st.form_submit_button('Create teacher and assignment')
        if go:
            if len(u.strip())<3 or len(full_name.strip())<2: st.error('Teacher ID must be 3+ characters and full name is required.')
            else:
                try:
                    with conn() as c:
                        c.execute("INSERT INTO users(username,password_hash,role,display_name,must_change_password) VALUES(?,?,'teacher',?,1)",(u.strip(),pw_hash(full_name.strip()),full_name.strip())); tid=c.execute('SELECT id FROM users WHERE username=?',(u.strip(),)).fetchone()['id']; c.execute('INSERT INTO assignments(teacher_id,section,subject) VALUES(?,?,?)',(tid,section,subject))
                    log(user['username'],'create_teacher',f'{u.strip()} / {section} / {subject}'); st.success(f'Teacher created. Initial password is their full name: {full_name.strip()}. They must change it after signing in.'); st.rerun()
                except sqlite3.IntegrityError: st.error('Username already exists.')
        st.subheader('Existing teachers and assignments')
        with conn() as c: ts=pd.read_sql_query("SELECT u.id,u.username,u.active,a.section,a.subject FROM users u LEFT JOIN assignments a ON u.id=a.teacher_id WHERE u.role='teacher' ORDER BY u.username",c)
        st.dataframe(ts,use_container_width=True,hide_index=True)
        if not ts.empty:
            tids=dict(zip(ts.username,ts.id)); chosen=st.selectbox('Teacher for additional assignment',list(tids));
            with st.form('assignment'):
                sec=st.selectbox('Section',sorted(df.Section.astype(str).unique()),key='sec2'); sub=st.selectbox('Subject',SUBJECTS,key='sub2'); add=st.form_submit_button('Add assignment')
            if add:
                try:
                    with conn() as c:c.execute('INSERT INTO assignments(teacher_id,section,subject) VALUES(?,?,?)',(tids[chosen],sec,sub))
                    log(user['username'],'assign_teacher',f'{chosen} / {sec} / {sub}'); st.success('Assignment added.'); st.rerun()
                except sqlite3.IntegrityError: st.warning('This assignment already exists.')
            deact=st.selectbox('Deactivate teacher (account access disabled)',list(tids))
            if st.button('Deactivate selected teacher'):
                with conn() as c:c.execute('UPDATE users SET active=0 WHERE id=?',(tids[deact],))
                log(user['username'],'deactivate_teacher',deact); st.success('Teacher deactivated.'); st.rerun()
    elif page=='Student records':
        st.subheader('Student records'); st.dataframe(scored,use_container_width=True,hide_index=True)
        st.download_button('Download all student risk report',scored.to_csv(index=False).encode(), 'student_risk_report.csv','text/csv')
        st.info('Student data is stored in data/students.csv. Uploading an Excel file can add or update records.')
    else:
        with conn() as c: audit=pd.read_sql_query('SELECT * FROM audit ORDER BY id DESC LIMIT 500',c)
        st.dataframe(audit,use_container_width=True,hide_index=True)

elif user['role']=='teacher':
    ass=assignments(user['id']); sections=sorted(ass.section.unique().tolist()) if not ass.empty else []
    if page=='Teacher overview':
        view=scored[scored.Section.isin(sections)] if sections else scored.iloc[0:0]
        a,b,c,d=st.columns(4); a.metric('Assigned students',len(view)); b.metric('Average predicted score',f"{view.Predicted_Score.mean():.1f}" if len(view) else '—'); c.metric('High risk',int((view.Risk_Level=='High Risk').sum())); d.metric('Assigned sections',len(sections)); st.bar_chart(view.Risk_Level.value_counts()); st.dataframe(view[['Roll_Number','Student_Name','Section','Predicted_Score','Risk_Level']],use_container_width=True,hide_index=True)
    elif page=='My assigned students':
        st.dataframe(ass,use_container_width=True,hide_index=True); view=scored[scored.Section.isin(sections)] if sections else scored.iloc[0:0]; st.dataframe(view,use_container_width=True,hide_index=True)
    elif page=='Update marks & attendance':
        view=df[df.Section.isin(sections)].copy() if sections else df.iloc[0:0].copy()
        if view.empty: st.warning('No sections assigned. Ask the admin to assign a section and subject.')
        else:
            roll=st.selectbox('Student',view.Roll_Number+' — '+view.Student_Name); idx=view.index[view.Roll_Number+' — '+view.Student_Name==roll][0]; s=view.loc[idx]
            with st.form('update_marks'):
                att=st.number_input('Attendance (%)',0.0,100.0,float(s.Attendance)); assm=st.number_input('Assignment average (%)',0.0,100.0,float(s.Assignment_Average)); internal=st.number_input('Internal assessment (%)',0.0,100.0,float(s.Internal_Assessment)); cg=st.number_input('Current CGPA',0.0,10.0,float(s.Current_CGPA)); subjectvals={sub:st.number_input(f'{sub} marks (%)',0.0,100.0,float(s[col])) for sub,col in SUBJECT_COLS.items()}; save=st.form_submit_button('Save student marks')
            if save:
                df.loc[idx,'Attendance']=att; df.loc[idx,'Assignment_Average']=assm; df.loc[idx,'Internal_Assessment']=internal; df.loc[idx,'Current_CGPA']=cg
                for sub,col in SUBJECT_COLS.items():df.loc[idx,col]=subjectvals[sub]
                df.to_csv(CSV,index=False); log(user['username'],'update_marks',str(s.Roll_Number)); st.success('Saved to data/students.csv. Refreshing predictions.'); st.cache_resource.clear(); st.rerun()
    
    elif page == 'Upload Excel':
        st.subheader("Upload Student Records")

        st.write(
            "Upload an Excel or CSV file to validate student records "
            "and analyze their academic risk."
        )

        st.code(
            'Roll_Number,Attendance,Assignment_Average,Internal_Assessment,Python_Programming\n'
            'PU20240001,85,78,74,80',
            language='csv'
        )

        up = st.file_uploader(
            'Choose Excel or CSV',
            type=['xlsx', 'xls', 'csv']
        )

        if up:
            try:
                incoming = (
                    pd.read_csv(up)
                    if up.name.lower().endswith('.csv')
                    else pd.read_excel(up)
                )
            except Exception as ex:
                st.error(f'Could not read file: {ex}')
                st.stop()

            st.write("### Uploaded Records")
            st.dataframe(incoming.head(20), use_container_width=True)

            if 'Roll_Number' not in incoming.columns:
                st.error('Required column missing: Roll_Number')

            elif st.button('Validate and Analyze Risk', use_container_width=True):

                allowed = set(
                    df.loc[df.Section.isin(sections), 'Roll_Number'].astype(str)
                )

                allowed_cols = set(FEATURES + list(SUBJECT_COLS.values()))
                valid_rows = []
                skipped = []

                for _, r in incoming.iterrows():
                    roll = str(r['Roll_Number']).strip()

                    if roll not in allowed:
                        skipped.append(roll)
                        continue

                    match = df.index[df.Roll_Number.astype(str) == roll]

                    if len(match) == 0:
                        skipped.append(roll)
                        continue

                    ix = match[0]
                    updated_values = {}

                    for col in allowed_cols.intersection(incoming.columns):
                        val = pd.to_numeric(
                            pd.Series([r[col]]),
                            errors='coerce'
                        ).iloc[0]

                        if pd.isna(val):
                            continue

                        if col in (
                            ['Attendance', 'Assignment_Average',
                            'Internal_Assessment', 'Previous_Scores']
                            + list(SUBJECT_COLS.values())
                        ):
                            lo, hi = 0, 100
                        elif 'CGPA' in col:
                            lo, hi = 0, 10
                        elif col == 'Sleep_Hours':
                            lo, hi = 0, 24
                        else:
                            lo, hi = 0, 100

                        if not lo <= val <= hi:
                            skipped.append(f'{roll} ({col}: invalid range)')
                            continue

                        updated_values[col] = val

                # Analyze uploaded values without changing the database yet
                    student_record = df.loc[ix].copy()

                    for col, val in updated_values.items():
                        student_record[col] = val

                    valid_rows.append(student_record)

                if valid_rows:
                    analysis_df = pd.DataFrame(valid_rows).reset_index(drop=True)

                # Use the existing trained Random Forest model
                    analyzed = score_df(analysis_df, model)

                    st.success(
                        f'Risk analysis completed for {len(analyzed)} student(s).'
                    )

                    st.subheader("Uploaded Student Risk Analysis")

                    total = len(analyzed)
                    avg_score = analyzed['Predicted_Score'].mean()

                    risk_counts = (
                        analyzed['Risk_Level']
                        .value_counts()
                        .reindex(
                            ['Low Risk', 'Medium Risk', 'High Risk'],
                            fill_value=0
                        )
                    )

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric("Students Analyzed", total)
                    c2.metric("Average Predicted Score", f"{avg_score:.2f}")
                    c3.metric("High Risk Students", int(risk_counts['High Risk']))
                    c4.metric("Medium Risk Students", int(risk_counts['Medium Risk']))

                    st.subheader("Risk Distribution")

                    risk_chart = pd.DataFrame({
                        'Risk Level': risk_counts.index,
                        'Students': risk_counts.values
                    })

                    st.bar_chart(
                        risk_chart.set_index('Risk Level')
                    )

                    st.subheader("Student-wise Risk Report")

                    display_cols = [
                        col for col in [
                            'Roll_Number',
                            'Student_Name',
                            'Section',
                            'Predicted_Score',
                            'Risk_Level',
                            'Attendance',
                            'Current_CGPA',
                            'Backlogs'
                        ]
                        if col in analyzed.columns
                    ]

                    st.dataframe(
                        analyzed[display_cols],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Import Records")

                    if st.button('Confirm and Import Records'):
                        for record in valid_rows:
                            roll = str(record['Roll_Number']).strip()
                            ix = df.index[df.Roll_Number.astype(str) == roll][0]

                            for col in allowed_cols.intersection(incoming.columns):
                                if col in record.index:
                                    val = pd.to_numeric(
                                        pd.Series([record[col]]),
                                        errors='coerce'
                                    ).iloc[0]

                                    if pd.notna(val):
                                        df.loc[ix, col] = val

                        df.to_csv(CSV, index=False)

                        log(
                            user['username'],
                            'excel_import',
                            f'updated={len(valid_rows)}; skipped={len(skipped)}'
                        )

                        st.success(
                            f'{len(valid_rows)} student record(s) imported successfully.'
                        )

                        if skipped:
                            st.warning(
                                'Skipped/unmatched rows: ' + ', '.join(skipped[:30])
                            )

                        st.cache_resource.clear()
                        st.rerun()

                else:
                    st.warning(
                        'No matching students found in your assigned sections.'
                    )

                if skipped:
                    st.warning(
                        'Skipped/unmatched rows: ' + ', '.join(skipped[:30])
                )

    elif page=='Student performance':
        view=scored[scored.Section.isin(sections)] if sections else scored.iloc[0:0]
        if view.empty: st.warning('No assigned students yet.')
        else:
            roll=st.selectbox('Select student',view.Roll_Number+' — '+view.Student_Name); s=view.loc[view.Roll_Number+' — '+view.Student_Name==roll].iloc[0]; a,b,c,d=st.columns(4); a.metric('Predicted score',f'{s.Predicted_Score:.1f}/100'); b.metric('Risk level',s.Risk_Level); c.metric('Attendance',f'{s.Attendance}%'); d.metric('CGPA',f'{s.Current_CGPA:.2f}'); st.dataframe(pd.DataFrame({'Subject':list(SUBJECT_COLS.keys()),'Marks':[s[col] for col in SUBJECT_COLS.values()]}),use_container_width=True,hide_index=True); st.write('Risk factors'); st.write('Attendance below 75%' if s.Attendance<75 else 'Attendance currently at/above 75%'); st.write('Assignment average below 60%' if s.Assignment_Average<60 else 'Assignment average currently at/above 60%'); st.write('Current CGPA below 6.5' if s.Current_CGPA<6.5 else 'Current CGPA currently at/above 6.5')
    elif page=='What-if analysis':
        view=scored[scored.Section.isin(sections)] if sections else scored.iloc[0:0]
        if view.empty: st.warning('No assigned students yet.')
        else:
            roll=st.selectbox('Student for simulation',view.Roll_Number+' — '+view.Student_Name); s=view.loc[view.Roll_Number+' — '+view.Student_Name==roll].iloc[0]; row=s[FEATURES].to_frame().T
            h=st.slider('Daily study hours',0.0,8.0,float(s.Hours_Studied),.5); att=st.slider('Attendance (%)',0,100,int(s.Attendance)); assm=st.slider('Assignment average',0,100,int(s.Assignment_Average)); cg=st.slider('Current CGPA',0.0,10.0,float(s.Current_CGPA),.1); row.loc[:,'Hours_Studied']=h; row.loc[:,'Attendance']=att; row.loc[:,'Assignment_Average']=assm; row.loc[:,'Current_CGPA']=cg; new=float(model.predict(row)[0]); a,b,c=st.columns(3); a.metric('Current estimate',f"{s.Predicted_Score:.1f}"); b.metric('What-if estimate',f'{new:.1f}'); c.metric('Change',f'{new-s.Predicted_Score:+.1f}'); st.caption('Simulation only; it does not alter actual student records and is not a guarantee.')
    else:
        view=scored[scored.Section.isin(sections)] if sections else scored.iloc[0:0]
        if view.empty: st.warning('No assigned students yet.')
        else:
            roll=st.selectbox('Student for explanation',view.Roll_Number+' — '+view.Student_Name); s=view.loc[view.Roll_Number+' — '+view.Student_Name==roll].iloc[0]; st.write(f"Predicted score: **{s.Predicted_Score:.1f}**; risk: **{s.Risk_Level}**")
            try:
                import shap
                explainer=shap.TreeExplainer(model); values=np.asarray(explainer.shap_values(s[FEATURES].astype(float).to_frame().T)).reshape(-1); exp=pd.DataFrame({'Feature':FEATURES,'Contribution':values}).sort_values('Contribution',key=lambda x:x.abs(),ascending=False); st.caption('SHAP contribution is relative to the model baseline; it describes model behavior, not causation.'); st.bar_chart(exp.set_index('Feature').head(10)['Contribution']); st.dataframe(exp,use_container_width=True,hide_index=True)
            except Exception: 
                exp=pd.DataFrame({'Feature':FEATURES,'Importance':model.feature_importances_}).sort_values('Importance',ascending=False); st.info('SHAP is unavailable. The chart below is global model feature importance, not a per-student SHAP explanation. Install shap to enable SHAP explanations.'); st.bar_chart(exp.set_index('Feature'))
else:
    if page == 'My performance':
        st.title("My Performance")

        roll = str(user.get('username', '')).strip()
        matches = df[
            df['Roll_Number'].astype(str).str.strip().str.casefold()
            == roll.casefold()
        ]

        if matches.empty:
            st.warning(
                "Your performance record was not found. "
                "Please contact your teacher."
            )
        else:
            s = score_df(matches, model).iloc[0]
            st.subheader(f"Welcome, {matches.iloc[0]['Student_Name']}")

            a, b, c, d = st.columns(4)
            a.metric('Predicted score', f'{s.Predicted_Score:.1f}')
            b.metric('Risk level', s.Risk_Level)
            c.metric('CGPA', f'{s.Current_CGPA:.2f}')
            d.metric('Attendance', f'{s.Attendance}%')

            st.dataframe(
                pd.DataFrame({
                    'Subject': list(SUBJECT_COLS.keys()),
                    'Marks': [s[col] for col in SUBJECT_COLS.values()]
                }),
                use_container_width=True,
                hide_index=True
            )

    elif page == 'What-if analysis':
        roll = str(user.get('username', '')).strip()
        matches = df[
            df['Roll_Number'].astype(str).str.strip().str.casefold()
            == roll.casefold()
        ]

        if matches.empty:
            st.warning("Your performance record was not found.")
        else:
            s = matches.iloc[0]
            row = s[FEATURES].to_frame().T.copy()

            att = st.slider('Attendance (%)', 0, 100, int(s['Attendance']))
            assm = st.slider(
                'Assignment average (%)', 0, 100,
                int(s['Assignment_Average'])
            )
            cg = st.slider(
                'Current CGPA', 0.0, 10.0,
                float(s['Current_CGPA']), 0.1
            )
            hours = st.slider(
                'Daily study hours', 0.0, 8.0,
                float(s['Hours_Studied']), 0.5
            )

            row.loc[:, 'Attendance'] = att
            row.loc[:, 'Assignment_Average'] = assm
            row.loc[:, 'Current_CGPA'] = cg
            row.loc[:, 'Hours_Studied'] = hours

            current = float(score_df(matches, model).iloc[0]['Predicted_Score'])
            predicted = float(np.clip(model.predict(row)[0], 0, 100))

            a, b, c = st.columns(3)
            a.metric('Current estimate', f'{current:.1f}')
            b.metric('What-if estimate', f'{predicted:.1f}')
            c.metric('Change', f'{predicted - current:+.1f}')

            st.caption(
                'This is a simulation only. It does not change saved records.'
            )

    else:
        st.info(
            'Explainable AI is available to teachers for assigned students. '
            'Contact your teacher for an explanation.'
        )

st.divider();