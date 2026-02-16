from django.http import HttpResponse, JsonResponse
from django.shortcuts import render, redirect
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth import login,logout
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from django.contrib.staticfiles import finders
from django.contrib.auth.decorators import login_required
try:
	import speech_recognition as sr
	SR_AVAILABLE = True
except Exception:
	sr = None
	SR_AVAILABLE = False
import tempfile
import os
import subprocess
from shutil import which
try:
	from pydub import AudioSegment
	PydubAvailable = True
except Exception:
	PydubAvailable = False


def safe_lemmatize(lemmatizer, word, pos=None):
	"""Best-effort lemmatization; return the original token on NLTK corpus/runtime issues."""
	try:
		if pos:
			return lemmatizer.lemmatize(word, pos=pos)
		return lemmatizer.lemmatize(word)
	except Exception:
		return word

def home_view(request):
	return render(request,'home.html')


def about_view(request):
	return render(request,'about.html')


def contact_view(request):
	return render(request,'contact.html')

@login_required(login_url="login")
def animation_view(request):
	if request.method == 'POST':
		# prefer text field if provided
		text = request.POST.get('sen')
		error_message = ''
		transcribed = False
		# if an audio file was uploaded, try to transcribe it
		if 'audio_file' in request.FILES and not text:
			upl = request.FILES['audio_file']
			# write uploaded file to temporary file
			with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upl.name)[1]) as tmp:
				tmp.write(upl.read())
				tmp_path = tmp.name
			# ensure we have a wav file for recognizer
			wav_path = tmp_path
			if not tmp_path.lower().endswith('.wav'):
				converted = False
				conversion_error = ''
				# try pydub first if available
				if PydubAvailable:
					try:
						audio = AudioSegment.from_file(tmp_path)
						wav_fd, wav_path = tempfile.mkstemp(suffix='.wav')
						os.close(wav_fd)
						audio.export(wav_path, format='wav')
						converted = True
					except Exception as e:
						conversion_error += f'pydub conversion failed: {e} '

				# if pydub didn't convert, try ffmpeg if present
				if not converted:
					ffmpeg_path = which('ffmpeg')
					if ffmpeg_path:
						try:
							wav_fd, wav_path = tempfile.mkstemp(suffix='.wav')
							os.close(wav_fd)
							res = subprocess.run([ffmpeg_path, '-y', '-i', tmp_path, wav_path], capture_output=True, text=True)
							if res.returncode == 0:
								converted = True
							else:
								conversion_error += f"ffmpeg conversion failed: {res.stderr} "
						except Exception as e:
							conversion_error += f'ffmpeg error: {e} '
				# if still not converted, set an error
				if not converted:
					text = ''
					error_message = conversion_error or 'Uploaded file could not be converted to WAV for transcription. Install pydub and ffmpeg or upload a WAV file.'
			# transcribe if we have a wav and SpeechRecognition is available
			if wav_path and wav_path.lower().endswith('.wav'):
				if not SR_AVAILABLE:
					error_message = 'Server missing SpeechRecognition package; install SpeechRecognition to enable transcription.'
					text = text or ''
				else:
					recognizer = sr.Recognizer()
					try:
						with sr.AudioFile(wav_path) as source:
							audio_data = recognizer.record(source)
							# use Google's free API (requires internet)
							text = recognizer.recognize_google(audio_data)
							transcribed = True
					except sr.UnknownValueError:
						error_message = 'Could not understand audio.'
						text = ''
					except sr.RequestError as e:
						error_message = f'Request error from recognition service: {e}'
						text = ''
					except Exception as e:
						error_message = f'Transcription error: {e}'
			else:
				# not a wav file and pydub conversion failed
				if not text:
					error_message = error_message or 'Uploaded file could not be converted to WAV for transcription.'
			# cleanup temp files
			try:
				if os.path.exists(tmp_path):
					os.remove(tmp_path)
			except Exception:
				pass
			try:
				if wav_path != tmp_path and os.path.exists(wav_path):
					os.remove(wav_path)
			except Exception:
				pass
		# ensure text is a string
		text = text or ''
		# tokenizing the sentence
		text = text.lower()
		#tokenizing the sentence
		words = word_tokenize(text)

		tagged = nltk.pos_tag(words)
		tense = {}
		tense["future"] = len([word for word in tagged if word[1] == "MD"])
		tense["present"] = len([word for word in tagged if word[1] in ["VBP", "VBZ","VBG"]])
		tense["past"] = len([word for word in tagged if word[1] in ["VBD", "VBN"]])
		tense["present_continuous"] = len([word for word in tagged if word[1] in ["VBG"]])



		#stopwords that will be removed
		stop_words = set(["mightn't", 're', 'wasn', 'wouldn', 'be', 'has', 'that', 'does', 'shouldn', 'do', "you've",'off', 'for', "didn't", 'm', 'ain', 'haven', "weren't", 'are', "she's", "wasn't", 'its', "haven't", "wouldn't", 'don', 'weren', 's', "you'd", "don't", 'doesn', "hadn't", 'is', 'was', "that'll", "should've", 'a', 'then', 'the', 'mustn', 'i', 'nor', 'as', "it's", "needn't", 'd', 'am', 'have',  'hasn', 'o', "aren't", "you'll", "couldn't", "you're", "mustn't", 'didn', "doesn't", 'll', 'an', 'hadn', 'whom', 'y', "hasn't", 'itself', 'couldn', 'needn', "shan't", 'isn', 'been', 'such', 'shan', "shouldn't", 'aren', 'being', 'were', 'did', 'ma', 't', 'having', 'mightn', 've', "isn't", "won't"])



		#removing stopwords and applying lemmatizing nlp process to words
		lr = WordNetLemmatizer()
		filtered_text = []
		for w,p in zip(words,tagged):
			if w not in stop_words:
				if p[1]=='VBG' or p[1]=='VBD' or p[1]=='VBZ' or p[1]=='VBN' or p[1]=='NN':
					filtered_text.append(safe_lemmatize(lr, w, pos='v'))
				elif p[1]=='JJ' or p[1]=='JJR' or p[1]=='JJS'or p[1]=='RBR' or p[1]=='RBS':
					filtered_text.append(safe_lemmatize(lr, w, pos='a'))

				else:
					filtered_text.append(safe_lemmatize(lr, w))


		#adding the specific word to specify tense
		words = filtered_text
		temp=[]
		for w in words:
			if w=='I':
				temp.append('Me')
			else:
				temp.append(w)
		words = temp
		probable_tense = max(tense,key=tense.get)

		if probable_tense == "past" and tense["past"]>=1:
			temp = ["Before"]
			temp = temp + words
			words = temp
		elif probable_tense == "future" and tense["future"]>=1:
			if "Will" not in words:
					temp = ["Will"]
					temp = temp + words
					words = temp
			else:
				pass
		elif probable_tense == "present":
			if tense["present_continuous"]>=1:
				temp = ["Now"]
				temp = temp + words
				words = temp


		filtered_text = []
		for w in words:
			path = w + ".mp4"
			f = finders.find(path)
			#splitting the word if its animation is not present in database
			if not f:
				for c in w:
					filtered_text.append(c)
			#otherwise animation of word
			else:
				filtered_text.append(w)
		words = filtered_text;


		return render(request,'animation.html',{'words':words,'text':text,'error_message':error_message})
	else:
		return render(request,'animation.html',{'error_message':''})


@login_required(login_url="login")
def transcribe_api(request):
	"""API endpoint for client-side audio transcription. Expects audio file in request.FILES['audio_data']"""
	if request.method != 'POST':
		return JsonResponse({'error': 'POST required'}, status=400)
	
	if 'audio_data' not in request.FILES:
		return JsonResponse({'error': 'audio_data file required'}, status=400)
	
	if not SR_AVAILABLE:
		return JsonResponse({'error': 'SpeechRecognition library not installed on server'}, status=500)
	
	audio_file = request.FILES['audio_data']
	wav_path = None
	tmp_path = None
	
	try:
		# save uploaded file to temp
		file_ext = os.path.splitext(audio_file.name)[1].lower() or '.wav'
		with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
			tmp.write(audio_file.read())
			tmp_path = tmp.name
		
		# if not WAV, try to convert
		wav_path = tmp_path
		if not tmp_path.lower().endswith('.wav'):
			if PydubAvailable:
				try:
					audio = AudioSegment.from_file(tmp_path)
					wav_fd, wav_path = tempfile.mkstemp(suffix='.wav')
					os.close(wav_fd)
					audio.export(wav_path, format='wav')
				except Exception as e:
					# try ffmpeg as fallback
					ffmpeg_path = which('ffmpeg')
					if ffmpeg_path:
						try:
							wav_fd, wav_path = tempfile.mkstemp(suffix='.wav')
							os.close(wav_fd)
							res = subprocess.run([ffmpeg_path, '-y', '-i', tmp_path, wav_path], 
												capture_output=True, text=True, timeout=30)
							if res.returncode != 0:
								return JsonResponse({'error': f'Audio conversion failed: {res.stderr}'}, status=400)
						except Exception as e2:
							return JsonResponse({'error': f'Audio conversion error: {e2}'}, status=400)
					else:
						return JsonResponse({'error': f'Cannot convert audio file format. Upload a WAV file or install ffmpeg.'}, status=400)
		
		# transcribe
		recognizer = sr.Recognizer()
		with sr.AudioFile(wav_path) as source:
			audio_data = recognizer.record(source)
			text = recognizer.recognize_google(audio_data)
		
		return JsonResponse({'text': text})
	
	except sr.UnknownValueError:
		return JsonResponse({'error': 'Could not understand the audio.'}, status=400)
	except sr.RequestError as e:
		return JsonResponse({'error': f'Recognition service error: {str(e)}'}, status=500)
	except Exception as e:
		import traceback
		print(f'Transcription error: {e}')
		traceback.print_exc()
		return JsonResponse({'error': f'Transcription error: {str(e)}'}, status=500)
	finally:
		# cleanup temp files
		for path in [tmp_path, wav_path]:
			if path and os.path.exists(path):
				try:
					os.remove(path)
				except:
					pass


def signup_view(request):
	if request.method == 'POST':
		form = UserCreationForm(request.POST)
		if form.is_valid():
			user = form.save()
			login(request,user)
			# log the user in
			return redirect('animation')
	else:
		form = UserCreationForm()
	return render(request,'signup.html',{'form':form})



def login_view(request):
	if request.method == 'POST':
		form = AuthenticationForm(data=request.POST)
		if form.is_valid():
			#log in user
			user = form.get_user()
			login(request,user)
			if 'next' in request.POST:
				return redirect(request.POST.get('next'))
			else:
				return redirect('animation')
	else:
		form = AuthenticationForm()
	return render(request,'login.html',{'form':form})


def logout_view(request):
	logout(request)
	return redirect("home")
